"""Turn scored candidate events into a legal lineage.

Each candidate event gets the weight `pair_logit - null_logit(group) - bias`. The chosen set
maximises the total weight of events with positive weight, subject to: at most one event per
group, each newborn used as a child at most once, no events for a mother after her track has
ended, and at least `min_cycle` frames between two events of one mother. The problem is solved
exactly with `scipy.optimize.milp`; a greedy best-first pass under the same constraints is the
fallback.
"""

from __future__ import annotations

import numpy as np

from cellsam3.video.lineage.frontier import Lineage

try:
    from scipy.optimize import Bounds, LinearConstraint, milp as _milp
    from scipy.sparse import csr_matrix
except Exception:  # noqa: BLE001
    _milp = None

KIND = {0: "self", 1: "new"}


def build_events(c: dict, logits: dict, bias: float) -> list[dict]:
    """One event dict per candidate pair, with its decode weight `w`."""
    nl, pl = logits["null_logit"], logits["pair_logit"]
    if len(pl) != len(c["pair_group"]) or len(nl) != len(c["group_meta"]):
        raise ValueError("logits do not match the candidate arrays")
    out = []
    for p, g in enumerate(c["pair_group"].tolist()):
        m, t, _tm = (int(x) for x in c["group_meta"][g])
        kids = [
            (KIND[int(c["opt_meta"][i, 1])], int(c["opt_meta"][i, 2]))
            for i in c["pair_idx"][p]
        ]
        out.append(
            {
                "g": g,
                "p": p,
                "mother": m,
                "t": t,
                "children": kids,
                "w": float(pl[p] - nl[g] - bias),
            }
        )
    return out


def _constraint_sets(
    evs: list[dict], mother_end: dict, min_cycle: int
) -> list[list[int]]:
    """Groups of event indices of which at most one may be chosen."""
    sets: dict[tuple, list[int]] = {}
    for i, e in enumerate(evs):
        sets.setdefault(("g", e["g"]), []).append(i)
        for k, lab in e["children"]:
            if k == "new":
                sets.setdefault(("child", lab), []).append(i)
        if e["t"] > mother_end.get(e["mother"], 10**9):
            sets.setdefault(("dead", e["mother"]), []).append(i)
    rows = [v for v in sets.values() if len(v) > 1]
    by_m: dict[int, list[int]] = {}
    for i, e in enumerate(evs):
        by_m.setdefault(e["mother"], []).append(i)
    for ids in by_m.values():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                ea, eb = evs[ids[a]], evs[ids[b]]
                if ea["g"] != eb["g"] and abs(ea["t"] - eb["t"]) < min_cycle:
                    rows.append([ids[a], ids[b]])
    return rows


def _greedy(evs, rows):
    member: dict[int, list[int]] = {}
    for r, ids in enumerate(rows):
        for i in ids:
            member.setdefault(i, []).append(r)
    used, pick = set(), []
    for i in sorted(
        range(len(evs)), key=lambda i: (-evs[i]["w"], evs[i]["t"], evs[i]["g"])
    ):
        rs = member.get(i, [])
        if any(r in used for r in rs):
            continue
        used.update(rs)
        pick.append(i)
    return pick


def decode(events, mother_end, min_cycle=2, solver="milp", time_limit=60.0):
    """Choose a consistent event set. Returns `(chosen events, info)`."""
    evs = [e for e in events if e["w"] > 0]
    info = {"n_positive": len(evs)}
    if not evs:
        info["solver"] = solver if solver == "greedy" else "milp"
        return [], info
    rows = _constraint_sets(evs, mother_end, min_cycle)
    pick = None
    if solver == "milp":
        if _milp is None:
            info["solver"] = "greedy(fallback: scipy.optimize.milp unavailable)"
        else:
            n = len(evs)
            if rows:
                data = [1.0] * sum(len(r) for r in rows)
                ri = [k for k, r in enumerate(rows) for _ in r]
                ci = [i for r in rows for i in r]
                A = csr_matrix((data, (ri, ci)), shape=(len(rows), n))
                cons = [LinearConstraint(A, -np.inf, 1.0)]
            else:
                cons = []
            res = _milp(
                c=-np.array([e["w"] for e in evs]),
                integrality=np.ones(n),
                bounds=Bounds(0, 1),
                constraints=cons,
                options={"time_limit": time_limit},
            )
            if res.status in (0, 1) and res.x is not None:
                # status 1 = time limit: HiGHS returns its feasible incumbent
                pick = [i for i in range(n) if res.x[i] > 0.5]
                info["solver"] = "milp" if res.status == 0 else "milp(time_limit)"
            else:
                info["solver"] = f"greedy(fallback: milp status {res.status})"
    else:
        info["solver"] = "greedy"
    if pick is None:
        pick = _greedy(evs, rows)
    chosen = set(pick)
    for r in rows:
        assert sum(i in chosen for i in r) <= 1, ("constraint violated", r)
    info["n_chosen"] = len(pick)
    return [
        evs[i] for i in sorted(pick, key=lambda i: (evs[i]["t"], evs[i]["mother"]))
    ], info


def _base_index(lin: Lineage) -> dict:
    idx: dict[int, list[int]] = {}
    for k, s in lin.segs.items():
        idx.setdefault(s["base"], []).append(k)
    return idx


def apply_base_events(lin: Lineage, chosen: list[dict]) -> dict:
    """Apply chosen events in time order. A mother alive at the event frame is cut there and
    her tail becomes the "self" child. Returns `{applied, skipped}`."""
    stats = lin.stats
    applied, skipped = 0, {}
    by_base = _base_index(lin)
    parents = {s["parent"] for s in lin.segs.values() if s["parent"]}

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for ev in sorted(chosen, key=lambda e: (e["t"], e["mother"])):
        m, t = ev["mother"], ev["t"]
        tm = min(t - 1, int(stats[m]["e"]))
        sid = next(
            (
                k
                for k in by_base.get(m, ())
                if lin.segs[k]["b"] <= tm <= lin.segs[k]["e"]
            ),
            None,
        )
        if sid is None:
            skip("mother_segment_missing")
            continue
        if sid in parents:
            skip("mother_already_divided")
            continue
        seg = lin.segs[sid]
        alive = seg["b"] < t <= seg["e"]
        has_self = any(k == "self" for k, _ in ev["children"])
        if has_self and not alive:
            skip("self_child_but_mother_dead")
            continue
        news = [lab for k, lab in ev["children"] if k == "new"]
        if any(
            lab not in lin.segs or lin.segs[lab]["b"] != t or lin.segs[lab]["parent"]
            for lab in news
        ):
            skip("newborn_not_free_at_t")
            continue
        tail = lin.cut(sid, t) if alive else None
        if tail is not None:
            by_base[seg["base"]].append(tail)
        kids = [tail if k == "self" else lab for k, lab in ev["children"]]
        if tail is not None and tail not in kids:
            lin.segs[tail]["parent"] = 0
        for k in kids:
            lin.segs[k]["parent"] = sid
        parents.add(sid)
        applied += 1
    return {"applied": applied, "skipped": skipped}


def check_lineage(lin: Lineage, stats: dict) -> list[str]:
    """Violations of the CTC lineage rules (empty list = legal)."""
    v, kids = [], {}
    for k, s in lin.segs.items():
        p = s["parent"]
        if p:
            kids[p] = kids.get(p, 0) + 1
            if p not in lin.segs:
                v.append(f"seg {k}: parent {p} missing")
            elif lin.segs[p]["e"] >= s["b"]:
                v.append(
                    f"seg {k} starts at {s['b']} but parent {p} ends at {lin.segs[p]['e']}"
                )
    v += [f"seg {p}: {n} children" for p, n in kids.items() if n > 2]
    by_base: dict[int, list] = {}
    for s in lin.segs.values():
        by_base.setdefault(s["base"], []).append((s["b"], s["e"]))
    for base, st in stats.items():
        cover = sorted(by_base.get(base, ()))
        frames = [t for b, e in cover for t in range(b, e + 1)]
        if frames != list(range(int(st["b"]), int(st["e"]) + 1)):
            v.append(f"base {base}: frames not owned exactly once")
    return v


def decode_sequence(
    c, logits, stats, bias, min_cycle=2, solver="milp", time_limit=60.0
):
    """Decode a sequence's scored candidates into a lineage. Returns `(lineage, chosen, info)`."""
    lin = Lineage(stats)
    events = build_events(c, logits, bias)
    chosen, info = decode(
        events,
        {k: int(v["e"]) for k, v in stats.items()},
        min_cycle,
        solver,
        time_limit,
    )
    info.update(apply_base_events(lin, chosen))
    if info["skipped"]:
        # unreachable under the decoder's constraints: a bug or stale statistics
        raise RuntimeError(f"apply_base_events skipped events {info['skipped']}")
    bad = check_lineage(lin, stats)
    if bad:
        raise RuntimeError(f"illegal lineage ({len(bad)}): {bad[:5]}")
    return lin, chosen, info
