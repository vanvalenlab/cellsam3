"""The one place that knows every runtime patch and the order they must be applied in.

WHY THIS MODULE EXISTS
----------------------
There were ELEVEN `run_accelerate_training*.py` launchers. They shared a 59-line skeleton
(ptxas-before-torch, the fake single-process group, argparse, config load, train) and differed
only in *which patches they applied*. Median 80% identical. E5.3's muon launcher differed from
E0.0's by seven lines and still carried E0.0's docstring, stale usage line included.

Copy-pasting a launcher to add one `apply()` call is how you get:
  * E2.1 unlaunchable, because reusing the freezelang runner would have set MXFP8_ENABLE=1 and
    then silently trained in bf16;
  * the E0.8 perf bundle wired into 1 slurm of 21, so 20 runs paid +15% wall-clock and trained
    with frozen augmentation;
  * E5.2 and E5.3 unable to launch at all, because their copied slurms looked for mxfp8_patch.py
    in their own folder.

Every one of those is an ordering/wiring mistake that a registry makes impossible to express.
There is now ONE launcher (`scripts/train.py`) and one ordered list (`CANONICAL_ORDER`).

ORDER IS LOAD-BEARING — DO NOT REORDER CASUALLY
-----------------------------------------------
The patches are monkeypatches that WRAP trainer methods:

    orig = AccelerateTrainer._configure_freezing
    def wrapper(self):
        orig(self)          # <- everything applied BEFORE me runs here
        ...my effect...     # <- my effect runs AFTER
    AccelerateTrainer._configure_freezing = wrapper

So the LAST patch applied is the OUTERMOST wrapper, and its effect runs LAST. That inverts the
intuition: "apply mxfp8 last" means "let mxfp8's swap see the final requires_grad state".

  freeze_language, staged_unfreeze   mutate requires_grad  -> must run BEFORE mxfp8 snapshots it
  presence_trim, boundary, mask_chunk  touch the loss      -> independent of the freeze seam
  mxfp8                              swaps Linear->MXLinear, snapshotting requires_grad by
                                     qualified name -> LAST of the _configure_freezing wrappers
  muon                               wraps _setup_optimizer and needs the POST-swap param
                                     groups -> after mxfp8
  ema                                wraps the optimizer step -> after everything

A NOTE ON THE OLD ORDERING INCONSISTENCY (analyzed, benign)
-----------------------------------------------------------
E2.1 applied freeze_language BEFORE mxfp8; E1.4/E2.2/E2.3 applied it AFTER. That looks like it
should change the numerics, and it does not: `mxfp8_patch._classify_linears` picks eligible
layers by NAME SUBSTRING and SHAPE DIVISIBILITY only -- never by `requires_grad` -- so the swap
set is identical either way, and the language backbone ends up frozen in both orders. The only
thing that differed was mxfp8's rg_snapshot value, which its own comment calls
"belt-and-suspenders" because MXLinear reuses the same Parameter under the same fqn.
The canonical order below is the one the invariant documents, and it is now the only one
expressible.
"""
import importlib
import logging
import os

logger = logging.getLogger(__name__)

# All shipped patches live in this package (cellsam3.training.patches). The internal
# experiment-arm patches that used to be resolved out of experiments/<arm>/ are not part
# of the public release; only the core + flagship-recipe patches are registered below.
_PKG = __name__.rsplit(".", 1)[0]  # "cellsam3.training.patches"


class Patch:
    """One runtime patch: where it lives, how it is gated, why it sits where it sits."""

    def __init__(self, name, module, gate_env=None, self_gating=False,
                 allow_noop=False, note=""):
        self.name = name
        self.module = module          # module name within cellsam3.training.patches
        self.gate_env = gate_env      # env var that can force it on/off
        self.self_gating = self_gating  # True -> apply() reads its own env var and may no-op
        # allow_noop: this patch is an *airbag*, not a recipe change. Naming it without its env
        # var set is legitimate (it simply stays disarmed). For everything else, a named patch
        # that silently no-ops means the arm trains the stock recipe under an experiment's
        # name -- so that is a hard error.
        self.allow_noop = allow_noop
        self.note = note

    def load(self):
        try:
            return importlib.import_module(f"{_PKG}.{self.module}")
        except ImportError as e:
            raise RuntimeError(
                f"[patch_registry] patch '{self.name}' declares module '{self.module}' in "
                f"{_PKG}, but it will not import: {e}. Refusing to silently skip it -- "
                "a patch that no-ops is how an arm ends up training the wrong recipe."
            ) from e


# ---------------------------------------------------------------------------
# THE REGISTRY. Order here IS the application order. See the module docstring.
# ---------------------------------------------------------------------------
#
# NOTE (public release): only the core + flagship-recipe patches ship here. The internal
# experiment-arm patches (staged_unfreeze, presence_trim, boundary_loss, muon, ema, ddp_diag)
# lived under experiments/<arm>/ and are not part of the public repository.
CANONICAL_ORDER = [
    Patch("freeze_language", "freeze_language_patch",
          gate_env="FREEZE_LANGUAGE_BACKBONE",
          note="Freezes the CLIP text encoder (~385M). Mutates requires_grad -> before mxfp8."),

    Patch("mask_chunk", "mask_chunk_patch",
          gate_env="MASK_CHUNK_MAX_ELEMENTS", self_gating=True, allow_noop=True,
          note="OOM airbag for the dense mask loss. Stays disarmed unless "
               "MASK_CHUNK_MAX_ELEMENTS is set -- that is the intended default, not a mistake."),

    Patch("val_nms", "val_nms_patch",
          gate_env="VAL_NMS_IOU", self_gating=True, allow_noop=True,
          note="Eval-only: greedy mask-IoU NMS in validation (wraps CellMetrics.update). "
               "Disarmed unless VAL_NMS_IOU is set. Recipe-neutral for training."),

    # self_gating=True is LOAD-BEARING, added 2026-07-13. mxfp8_patch reads MXFP8_ENABLE itself
    # (`_enabled_from_env`) and returns quietly if it is falsy -- i.e. it self-gates -- but it was
    # NOT declared self_gating, so the registry's no-op guard never checked it. `MXFP8_ENABLE=0`
    # therefore trained PURE BF16 UNDER THE MXFP8 ARM'S NAME. Precision is global across this
    # campaign, so that one silently poisons every comparison in it.
    Patch("mxfp8", "mxfp8_patch",
          gate_env="MXFP8_ENABLE", self_gating=True,
          note="Swaps eligible nn.Linear -> torchao MXLinear. MUST be the last patch that "
               "wraps _configure_freezing, so its requires_grad snapshot is the final one."),
]

_BY_NAME = {p.name: p for p in CANONICAL_ORDER}


def available():
    return [p.name for p in CANONICAL_ORDER]


def _truthy(v):
    """Is this gate value ON?

    Gates come in two flavours and BOTH must work here:
      * boolean  -- MXFP8_ENABLE=1, EMA_ENABLED=0, MUON_ENABLED=true
      * numeric  -- BOUNDARY_LOSS_WEIGHT=0.5, MASK_CHUNK_MAX_ELEMENTS=1e9
    So `0.5` is ON (a real boundary weight) and `0` is OFF, but a naive
    `v in ("1","true","yes","on")` would call 0.5 OFF and refuse a valid arm.

    A value we cannot parse (a typo like "0.5f", or an empty string) is NOT truthy, so it
    gets refused loudly rather than silently disarming the arm -- which is how E2.3 trained
    clDice as dead code on every step.
    """
    if v is None:
        return False
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    try:
        return float(s) != 0.0
    except ValueError:
        return False


def apply_patches(requested):
    """Apply `requested` patches in CANONICAL_ORDER. Fail loud on anything unexpected.

    `requested` is the list of patch names from `--patches`. Naming a patch here means
    "this arm wants it ON". Its env var still wins if explicitly set, so an A/B can flip
    one off without touching code -- the same override contract perf_bundle uses.
    """
    requested = [r.strip() for r in requested if r.strip()]

    unknown = [r for r in requested if r not in _BY_NAME]
    if unknown:
        raise SystemExit(
            f"[patch_registry] unknown patch(es): {', '.join(unknown)}\n"
            f"                 available: {', '.join(available())}"
        )

    if not requested:
        logger.info("[patch_registry] no arm patches requested (stock recipe).")
        return

    # Apply in registry order, NOT the order the user typed them. The user cannot get the
    # order wrong because the user does not choose it.
    ordered = [p for p in CANONICAL_ORDER if p.name in requested]
    logger.info("[patch_registry] applying in canonical order: %s",
                " -> ".join(p.name for p in ordered))

    for p in ordered:
        mod = p.load()

        if p.self_gating:
            # These read their own env var inside apply(). If the arm asked for a RECIPE patch
            # but its gate is FALSY, the patch silently no-ops and the arm trains the stock
            # recipe under an experiment's name. Refuse. (Airbags are exempt: staying disarmed
            # is what they are supposed to do.)
            #
            # THIS USED TO TEST `p.gate_env not in os.environ` -- PRESENCE, not truthiness. So
            # BOUNDARY_LOSS_WEIGHT=0 / MUON_ENABLED=0 / EMA_ENABLED=0 / MXFP8_ENABLE=0 all PASSED
            # the guard, and then each patch read its own falsy gate and turned itself off. That
            # is EXACTLY the E2.3 clDice-as-dead-code incident this guard exists to prevent: the
            # guard was checking that someone had typed the variable, not that they had turned it
            # ON. `_float_env` also swallows ValueError, so a typo ("0.5f", "") disarms an arm
            # just as silently. Fixed 2026-07-13.
            gate_val = os.environ.get(p.gate_env) if p.gate_env else None
            if p.gate_env and not _truthy(gate_val) and not p.allow_noop:
                raise SystemExit(
                    f"[patch_registry] --patches names '{p.name}', but {p.gate_env}="
                    f"{gate_val!r} is not truthy, so the patch would silently do NOTHING and the "
                    f"arm would train the stock recipe under an experiment's name. "
                    f"Set {p.gate_env} to a truthy value in the slurm."
                )
            mod.apply()
        else:
            # Explicitly requested -> on, unless the env var explicitly says otherwise.
            enabled = _truthy(os.environ.get(p.gate_env, "1")) if p.gate_env else True
            if not enabled:
                logger.warning("[patch_registry] %s requested but %s=%s -> DISABLED (A/B override)",
                               p.name, p.gate_env, os.environ.get(p.gate_env))
            mod.apply(enabled=enabled)

        logger.info("[patch_registry]   applied %-16s %s", p.name, p.note.split(".")[0])
