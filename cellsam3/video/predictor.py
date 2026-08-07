"""Building SAM 3.1's multiplex video model with CellSAM3's detector in it.

**Two checkpoints, and both are required.** The deployed video stack is a detector feeding a
tracker, and CellSAM3 fine-tunes only the detector:

  * ``base_weights`` — Meta's released SAM 3.1 multiplex composite. Supplies the video
    pathway: the memory encoder, the memory attention and the mask propagation that carry
    identity between frames. Not distributed by us.
  * ``weights`` — the CellSAM3 checkpoint. Supplies the trunk, the necks and the detection
    head, i.e. everything that decides what a cell is.

⚠️ **LOAD THE WHOLE DETECTOR, NOT JUST THE BACKBONE.** The deployed detector has 1166 tensors;
``backbone.*`` is 769 of them. The remaining 397 — ``transformer`` (283), ``geometry_encoder``
(76), ``segmentation_head`` (28), ``dot_prod_scoring`` (10) — are the part that decides what a
cell IS, and they exist in the CellSAM3 checkpoint. Loading only the backbone leaves a
cell-adapted trunk feeding a stock SAM 3.1 head, which is a configuration that looks correct
(the coverage fraction reads 769/769) and detects **nothing at all** on many modalities.
Measured: loading the head took detection from 5/10 to 10/10 Cell Tracking Challenge datasets,
with every dataset that already worked also improving.

**And the decoder must be grown first.** CellSAM3 trains with more decoder queries than stock
SAM 3 ships, so ``query_embed`` and ``reference_points`` fail the shape check and are silently
dropped unless the bank is expanded before loading. `num_queries` is read from the checkpoint
for exactly the reason ``cellsam3.model.load_model`` reads it: a knob the caller cannot guess
right is a knob that gets set wrong.

Coverage is asserted per namespace and the count of tensors that ACTUALLY CHANGED is reported,
because name and shape can agree while semantics differ -- and an overlay that silently no-ops
is indistinguishable from one that worked, except in that number.
"""

from __future__ import annotations

from collections import Counter

#: Where each CellSAM3 checkpoint prefix belongs in the deployed video model.
_ROUTES = [
    ("backbone.", "detector."),
    ("transformer.", "detector."),
    ("geometry_encoder.", "detector."),
    ("segmentation_head.", "detector."),
    ("dot_prod_scoring.", "detector."),
]
#: CellSAM3-only heads with no counterpart in the deployed video graph.
_DROP = ("promptable_", "diam_head", "inst_interactive_predictor.")

#: Neck sub-modules whose presence differs between checkpoint flavours. Everything else is
#: required; see `_check_coverage`.
_NECK_GROUPS = ("sam2_convs", "interactive_convs", "propagation_convs")

#: SAM 3's Dual neck names its second conv stream `sam2_convs`; SAM 3.1's Tri neck calls the
#: equivalent stream `interactive_convs`. See `checkpoint_flavour`.
_DUAL_TO_TRI = ("sam2_convs", "interactive_convs")


def checkpoint_flavour(state_dict) -> str:
    """``"sam3.1"`` or ``"sam3"``, read from the weights rather than from a flag.

    ``interactive_convs`` / ``propagation_convs`` exist only in SAM 3.1's ``Sam3TriViTDetNeck``;
    ``sam2_convs`` only in SAM 3's ``Sam3DualViTDetNeck``. Mid-training checkpoints, exported
    ones and the base weights all carry the distinction, so there is nothing to configure.
    Mirrors ``cellsam3.model._is_sam31_checkpoint``.
    """
    if any("propagation_convs" in k or "interactive_convs" in k for k in state_dict):
        return "sam3.1"
    if any("sam2_convs" in k for k in state_dict):
        return "sam3"
    raise RuntimeError(
        "cannot tell whether this checkpoint is SAM 3 or SAM 3.1 shaped: it has neither "
        "`sam2_convs` nor `interactive_convs`/`propagation_convs`. Refusing to guess -- the "
        "wrong answer loads a neck into nothing and serves confident nonsense.")

#: Predictor-level cap on simultaneously tracked objects. SAM 3 defaults to 16, which silently
#: discards detections on any real field of cells; a confluent frame can carry several hundred.
DEFAULT_MAX_OBJECTS = 768


def _read_state_dict(path: str):
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}


def _grow_queries(demo, n_queries: int) -> dict:
    """Expand the detector decoder's query bank, preserving the shipped rows."""
    import torch

    dec = demo.detector.transformer.decoder
    before = int(dec.query_embed.weight.shape[0])
    if before == n_queries:
        return {"before": before, "after": before, "grown": False}
    torch.manual_seed(42)
    for name in ("query_embed", "reference_points"):
        old = getattr(dec, name).weight.data
        new = torch.nn.Embedding(n_queries, old.shape[1]).to(old.device)
        torch.nn.init.normal_(new.weight.data, std=0.02)
        keep = min(old.shape[0], n_queries)
        new.weight.data[:keep] = old[:keep]
        new.weight.data = new.weight.data.to(old.dtype)
        setattr(dec, name, new)
    dec.num_queries = n_queries
    return {"before": before, "after": n_queries, "grown": True}


def _group_of(deployed_key: str) -> str:
    """Sub-module a ``detector.backbone.*`` key belongs to (``trunk``, ``convs``, ...)."""
    parts = deployed_key.split(".")
    return parts[3] if len(parts) > 3 else parts[-1]


def _check_coverage(model_sd, mapped, flavour, weights, shape_bad, absent):
    """Raise if anything REQUIRED is uncovered; return what was deliberately left stock.

    The distinction is the point. The 397-tensor detection head must be covered by any
    checkpoint of either flavour, and leaving it stock is the silent catastrophe this function
    exists to prevent. The neck's conv streams are flavour-dependent: a SAM 3 checkpoint has no
    ``propagation_convs`` to give, and no amount of checking will conjure one.
    """
    uncovered = [k for k in model_sd if k.startswith("detector.") and k not in mapped]
    required = [k for k in uncovered if _group_of(k) not in _NECK_GROUPS]
    if required:
        raise RuntimeError(
            f"{len(required)} required detector tensors were not covered by {weights} "
            f"(groups: {dict(Counter(_group_of(k) for k in required))}). Loading a partial "
            f"detector is the failure this check exists to prevent -- a cell-adapted trunk "
            f"feeding a stock detection head detects nothing on many modalities while "
            f"reporting a healthy-looking coverage fraction. "
            f"shape mismatches: {shape_bad[:3]}, absent from the model: {absent[:3]}")
    return dict(Counter(_group_of(k) for k in uncovered))


def overlay_detector(demo, weights: str) -> dict:
    """Load a CellSAM3 checkpoint into the video model's detector. -> coverage report.

    **Works with both checkpoint flavours.** The video pathway only exists in SAM 3.1's
    multiplex model, so the base is always SAM 3.1 -- but the CellSAM3 fine-tune on top may be
    either shape, and which one is read from the weights:

    * **SAM 3.1 checkpoint** (Tri neck: ``convs`` + ``interactive_convs`` +
      ``propagation_convs``): every detector tensor is covered.
    * **SAM 3 checkpoint** (Dual neck: ``convs`` + ``sam2_convs``): ``sam2_convs`` is loaded
      into ``interactive_convs``, which is the same stream under the name the Tri neck gives
      it -- upstream itself aliases ``interactive <- sam2_backbone_out`` when the necks are
      shared. ``propagation_convs`` has no counterpart and stays as SAM 3.1 shipped it.

    That last point is less of a compromise than it looks: ``propagation_convs`` is the
    ViT->tracker bridge, and it has been measured bit-identical to stock SAM 3.1 in SAM
    3.1-shaped CellSAM3 checkpoints too -- cell fine-tuning does not currently touch it. So on
    this specific module a SAM 3 checkpoint is no worse off than a SAM 3.1 one. It is still
    reported in ``left_as_shipped`` rather than passed over in silence.
    """
    import torch

    cell = _read_state_dict(weights)
    flavour = checkpoint_flavour(cell)
    report = {"checkpoint_tensors": len(cell), "flavour": flavour}

    nq = cell.get("transformer.decoder.query_embed.weight")
    if nq is not None:
        report["queries"] = _grow_queries(demo, int(nq.shape[0]))

    model_sd = demo.state_dict()
    mapped, shape_bad, absent, dropped, remapped = {}, [], [], 0, 0
    for k, v in cell.items():
        if k.startswith(_DROP):
            dropped += 1
            continue
        tgt = next((dst + k for src, dst in _ROUTES if k.startswith(src)), None)
        if tgt is None:
            dropped += 1
            continue
        if flavour == "sam3" and f".{_DUAL_TO_TRI[0]}." in tgt:
            tgt = tgt.replace(f".{_DUAL_TO_TRI[0]}.", f".{_DUAL_TO_TRI[1]}.")
            remapped += 1
        ref = model_sd.get(tgt)
        if ref is None:
            absent.append(tgt)
        elif tuple(ref.shape) != tuple(v.shape):
            shape_bad.append((tgt, tuple(v.shape), tuple(ref.shape)))
        else:
            mapped[tgt] = v.to(ref.dtype)

    stray = [k for k in mapped if not k.startswith("detector.")]
    assert not stray, f"overlay would write outside detector.*: {stray[:5]}"

    left = _check_coverage(model_sd, mapped, flavour, weights, shape_bad, absent)

    before = {k: model_sd[k].clone() for k in mapped}
    demo.load_state_dict({**model_sd, **mapped}, strict=True)
    after = demo.state_dict()
    changed = sum(1 for k in mapped if not torch.equal(before[k], after[k]))

    total = sum(1 for k in model_sd if k.startswith("detector."))
    report.update(detector_tensors=total, overlaid=len(mapped),
                  uncovered=total - len(mapped), left_as_shipped=left, changed=changed,
                  shape_mismatch=len(shape_bad), absent=len(absent),
                  cellsam3_only_dropped=dropped,
                  sam2_convs_remapped=remapped,
                  by_group=dict(Counter(_group_of(k) for k in mapped)))
    if not changed:
        raise RuntimeError(
            f"overlay from {weights} changed 0 tensors -- it matched by name and shape and "
            f"then wrote the values that were already there. Check you passed a CellSAM3 "
            f"checkpoint and not the SAM 3.1 base.")
    return report


def is_assembled(state_dict) -> bool:
    """Does this checkpoint already contain BOTH halves of the video model?

    An assembled file is keyed ``detector.*`` / ``tracker.*`` -- the deployed model's own
    namespaces. A CellSAM3 checkpoint is keyed ``backbone.*`` / ``transformer.*`` / ... and has
    no tracker at all.
    """
    return (any(k.startswith("tracker.") for k in state_dict)
            and any(k.startswith("detector.") for k in state_dict))


def _build(base_path, max_objects, multiplex_count, use_fa3):
    from cellsam3 import _device as dev

    dev.shim_cuda_only_kernels()
    try:
        from sam3.model_builder import build_sam3_multiplex_video_predictor
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Video tracking requires Meta's SAM3 package on PYTHONPATH. Install it with:  "
            "pip install -e 'git+https://github.com/facebookresearch/sam3.git'"
        ) from e

    dev.patch_fused_mlp("cuda")
    dev.patch_pin_memory("cuda")
    return build_sam3_multiplex_video_predictor(
        checkpoint_path=str(base_path), max_num_objects=max_objects,
        multiplex_count=multiplex_count, use_fa3=use_fa3, use_rope_real=False,
    ).model


def load_video_model(weights: str, base_weights: str | None = None,
                     max_objects: int = DEFAULT_MAX_OBJECTS,
                     multiplex_count: int = 16, use_fa3: bool = False):
    """Load the video model. **One assembled file, or two halves.**

    ::

        demo, _ = load_video_model("cellsam3_video.pt")          # assembled -- nothing else
        demo, _ = load_video_model(cellsam3_pt, sam31_base_pt)   # two halves, assembled here

    Which form you passed is read from the file, not from an argument: an assembled checkpoint
    carries both ``detector.*`` and ``tracker.*``, a CellSAM3 one carries neither prefix. Build
    the assembled form with ``scripts/export_video_weights.py``; it is the one to hand to
    someone who just wants to run tracking.

    Parameters
    ----------
    weights : str
        An assembled video checkpoint, or a CellSAM3 checkpoint if ``base_weights`` is given.
        Local path, ``hf://``, ``https://``, or a registry name -- anything
        ``cellsam3.resolve_weights`` accepts.
    base_weights : str, optional
        Meta's SAM 3.1 multiplex composite. Needed only when ``weights`` is a bare CellSAM3
        checkpoint.
    max_objects : int
        Predictor-level cap on simultaneously tracked objects. See ``DEFAULT_MAX_OBJECTS``.
    use_fa3 : bool
        FlashAttention 3. Left OFF by default: the upstream builder turns it on with no
        hardware gate and it is not available on every card this package runs on.

    Returns the demo model (the object with ``init_state`` / ``add_prompt`` /
    ``propagate_in_video``) and a report describing what was loaded.
    """
    import torch

    from cellsam3._weights import resolve_weights

    path = str(resolve_weights(weights))
    sd = _read_state_dict(path)

    if base_weights is not None:
        if is_assembled(sd):
            raise ValueError(
                f"{weights} is already an assembled video checkpoint (it has both detector.* "
                f"and tracker.* weights), so base_weights must not be given -- passing one "
                f"would silently decide which tracker you actually get. Drop base_weights.")
        demo = _build(resolve_weights(base_weights), max_objects, multiplex_count, use_fa3)
        return demo, overlay_detector(demo, path)

    if not is_assembled(sd):
        raise ValueError(
            f"{weights} is not an assembled video checkpoint -- it has "
            f"{'no tracker.* weights' if not any(k.startswith('tracker.') for k in sd) else 'no detector.* weights'}. "
            f"Either pass base_weights=<SAM 3.1 multiplex composite> alongside it, or assemble "
            f"the two into one file with scripts/export_video_weights.py and pass that.")

    # An assembled file is a complete state dict for the deployed model, so the builder is used
    # only to construct the architecture -- but the decoder still has to be grown BEFORE the
    # strict load, or `query_embed` fails the shape check.
    demo = _build(path, max_objects, multiplex_count, use_fa3)
    report = {"checkpoint_tensors": len(sd), "source": "assembled"}
    nq = sd.get("detector.transformer.decoder.query_embed.weight")
    if nq is not None:
        report["queries"] = _grow_queries(demo, int(nq.shape[0]))

    model_sd = demo.state_dict()
    missing = sorted(set(model_sd) - set(sd))
    unexpected = sorted(set(sd) - set(model_sd))
    if missing or unexpected:
        raise RuntimeError(
            f"{weights} does not match the model it has to load into: {len(missing)} tensors "
            f"missing from the file (e.g. {missing[:3]}), {len(unexpected)} in the file with "
            f"no home (e.g. {unexpected[:3]}). It was probably assembled by merging state "
            f"dicts rather than by scripts/export_video_weights.py, which builds the model and "
            f"saves what it actually contains.")
    bad = [k for k in sd if tuple(model_sd[k].shape) != tuple(sd[k].shape)]
    if bad:
        raise RuntimeError(f"{len(bad)} tensors have the wrong shape, e.g. "
                           f"{[(k, tuple(sd[k].shape), tuple(model_sd[k].shape)) for k in bad[:3]]}")

    before = {k: model_sd[k].clone() for k in sd}
    demo.load_state_dict({k: v.to(model_sd[k].dtype) for k, v in sd.items()}, strict=True)
    after = demo.state_dict()
    # Count the halves SEPARATELY. Reporting `overlaid = len(sd)` against `detector_tensors`
    # printed "detector coverage 1623/1166" -- a ratio over 1 because the numerator counted
    # the tracker too. Cosmetic, but a coverage figure that cannot be read is worse than none,
    # and coverage figures are exactly what this module asks people to check.
    report.update(
        detector_tensors=sum(1 for k in model_sd if k.startswith("detector.")),
        tracker_tensors=sum(1 for k in model_sd if k.startswith("tracker.")),
        overlaid=sum(1 for k in sd if k.startswith("detector.")),
        tracker_loaded=sum(1 for k in sd if k.startswith("tracker.")),
        total_loaded=len(sd), uncovered=0, left_as_shipped={},
        changed=sum(1 for k in sd if not torch.equal(before[k], after[k])),
        flavour="assembled", cellsam3_only_dropped=0, shape_mismatch=0, absent=0,
        by_group=dict(Counter(k.split(".")[0] for k in sd)))
    return demo, report


def describe(report: dict) -> str:
    """One-line-per-fact summary of an overlay report, for logs."""
    if report.get("flavour") == "assembled":
        q = report.get("queries", {})
        return "\n".join([
            f"  assembled checkpoint, {report['total_loaded']} tensors "
            f"({report['overlaid']} detector + {report['tracker_loaded']} tracker)",
            *([f"  decoder queries {q['before']} -> {q['after']}"
               f"{' (grown)' if q['grown'] else ''}"] if q else []),
            f"  loaded strictly against the model: "
            f"{report['overlaid']}/{report['detector_tensors']} detector, "
            f"{report['tracker_loaded']}/{report['tracker_tensors']} tracker, "
            f"{report['changed']} tensors changed value",
        ])

    lines = [f"  {report['flavour']}-shaped checkpoint, {report['checkpoint_tensors']} "
             f"tensors; overlaid {report['overlaid']}, CellSAM3-only dropped "
             f"{report['cellsam3_only_dropped']}"]
    if report.get("sam2_convs_remapped"):
        lines.append(f"  sam2_convs -> interactive_convs on "
                     f"{report['sam2_convs_remapped']} tensors (SAM 3 Dual neck into the "
                     f"Tri neck's interactive stream)")
    if "queries" in report:
        q = report["queries"]
        lines.append(f"  decoder queries {q['before']} -> {q['after']}"
                     f"{' (grown)' if q['grown'] else ''}")
    lines.append(f"  detector coverage {report['overlaid']}/{report['detector_tensors']}, "
                 f"{report['changed']} tensors changed value")
    if report.get("left_as_shipped"):
        lines.append(f"  left as SAM 3.1 shipped them: {report['left_as_shipped']}")
    lines.append(f"  by group: {report['by_group']}")
    return "\n".join(lines)
