"""P5 lineage decode: event logits -> chosen division events -> a legal CTC lineage (`Lineage`).

Port of the reference (training repo `4b413174`): `linchallenge.p4_decode` 69-105,
`dag_schema.build_dag_events_schema` / `solve_dag_milp` / `build_constraint_sets` /
`_cut_rows_split_and_clump` / `_greedy` / `_sort_key` / `TrackEventDAG` / `apply_dag_events` /
`check_dag` / `project_to_ctc_lineage`, `lindecode.apply_base_events` / `_base_index` /
`check_lineage`, and `div_frontier.Lineage`.

**The v6 decode is greedy.** `lineage_p5.json` has `"solver": "highs"`, and `solve_dag_milp`
runs `scipy.optimize.milp` only when `solver == "milp"`; every other value takes the greedy packer
(`_greedy`, order key `(-w, t, g, i)`). The MILP branch is ported too and runs only for
`solver == "milp"`, as in the reference.

`stats` is the `div_frontier.load_stats` dict of the term stack:
`{label: {"b": first, "e": last, "a": areas, "cy": ..., "cx": ...}}` (only `b`, `e` are read here).

The output object `lin` (`decode(...)["lin"]`) is a `Lineage`, the exact type the reference passes
to `l138_val_data.build_trk_term_hybrid` as `lin_bstar`: it reads `lin.frame_map(n_frames)`
(`[{base_label: segment_id}]` per frame) and `lin.comp_tracks()` (`(N, 4)` int array
`[segment_id, b, e, parent]`, sorted by segment id).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

KIND = {0: "self", 1: "new", 2: "cut"}


# ---------------------------------------------------------------------------------------------- Lineage


class Lineage:
    """Segments of base tracks (`div_frontier.Lineage`). A split only cuts a segment; pixels never move.

    `segs[sid] = {"base", "b", "e", "parent"}`. The first segment of a base label keeps that label
    as its id, so an unedited lineage gives the input labels."""

    def __init__(self, stats):
        self.stats = stats
        self.segs = {
            int(lb): {"base": int(lb), "b": int(r["b"]), "e": int(r["e"]), "parent": 0}
            for lb, r in stats.items()
        }
        self._next = max(self.segs) + 1

    def copy(self):
        n = Lineage.__new__(Lineage)
        n.stats = self.stats
        n.segs = {k: dict(v) for k, v in self.segs.items()}
        n._next = self._next
        return n

    def cut(self, sid: int, t: int) -> int:
        """Cut segment `sid` so it ends at `t-1`; the tail `[t, e]` becomes a new segment."""
        s = self.segs[sid]
        assert s["b"] < t <= s["e"], (sid, t, s)
        nid = self._next
        self._next += 1
        self.segs[nid] = {"base": s["base"], "b": t, "e": s["e"], "parent": 0}
        s["e"] = t - 1
        return nid

    def by_birth(self):
        d: dict[int, list[int]] = {}
        for sid, s in self.segs.items():
            d.setdefault(s["b"], []).append(sid)
        return d

    def frame_map(self, n_frames: int):
        """`mapf[t][base_label] -> segment id`."""
        mapf = [dict() for _ in range(n_frames)]
        for sid, s in self.segs.items():
            for t in range(s["b"], s["e"] + 1):
                mapf[t][s["base"]] = sid
        return mapf

    def comp_tracks(self):
        rows = [
            [sid, s["b"], s["e"], s["parent"]] for sid, s in sorted(self.segs.items())
        ]
        return np.array(rows, dtype=int)

    def n_divisions(self):
        par = [s["parent"] for s in self.segs.values() if s["parent"]]
        c = {}
        for p in par:
            c[p] = c.get(p, 0) + 1
        return sum(1 for v in c.values() if v > 1)


# ---------------------------------------------------------------------------------------------- dag_schema


class TrackEventDAG:
    """Track-Event DAG with in-degree <= 2 and out-degree <= 2 (`dag_schema.TrackEventDAG`)."""

    def __init__(self, stats: dict):
        self.stats = stats
        self.segs: dict[int, dict] = {
            int(lb): {
                "base": int(lb),
                "b": int(r["b"]),
                "e": int(r["e"]),
                "parents": [],
                "event_type": "",
                "confidence": None,
            }
            for lb, r in stats.items()
        }
        self._next = (max(self.segs) + 1) if self.segs else 1
        self.hyperedges: list[dict] = []

    def cut(self, sid: int, t: int) -> int:
        s = self.segs[sid]
        assert s["b"] < t <= s["e"], (sid, t, s)
        nid = self._next
        self._next += 1
        self.segs[nid] = {
            "base": s["base"],
            "b": t,
            "e": s["e"],
            "parents": [],
            "event_type": "",
            "confidence": None,
        }
        s["e"] = t - 1
        return nid

    def frame_map(self, n_frames: int) -> list[dict[int, int]]:
        mapf = [dict() for _ in range(n_frames)]
        for sid, s in self.segs.items():
            for t in range(s["b"], s["e"] + 1):
                mapf[t][s["base"]] = sid
        return mapf


def _cut_rows_split_and_clump(evs: list[dict], min_cycle: int) -> list[list[int]]:
    cuts = [
        (i, lab, e["t"])
        for i, e in enumerate(evs)
        if e["etype"] == "split"
        for k, lab in e["children"]
        if k == "cut"
    ]
    if not cuts:
        return []
    rows: list[list[int]] = []
    same: dict[tuple, list[int]] = {}
    for i, lab, t in cuts:
        same.setdefault((lab, t), []).append(i)
    rows += [v for v in same.values() if len(v) > 1]

    by_s: dict[int, list] = {}
    for i, lab, t in cuts:
        by_s.setdefault(lab, []).append((i, t))
    for lst in by_s.values():
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                (ia, ta), (ib, tb) = lst[a], lst[b]
                if ia != ib and 0 < abs(ta - tb) < min_cycle:
                    rows.append([ia, ib])

    news: dict[tuple, list[int]] = {}
    moms: dict[tuple, list[int]] = {}
    for j, e in enumerate(evs):
        if e["etype"] == "split":
            moms.setdefault((e["mother"], e["t"]), []).append(j)
            for k, lab in e["children"]:
                if k == "new":
                    news.setdefault((lab, e["t"]), []).append(j)
        elif e["etype"] == "clump":
            for k, lab in e.get("children", ()):
                if k == "new":
                    news.setdefault((lab, e["t"]), []).append(j)

    for i, lab, t in cuts:
        for j in news.get((lab, t), []) + moms.get((lab, t), []):
            if j != i:
                rows.append([i, j])
    return rows


def build_constraint_sets(
    evs: list[dict],
    mother_end: dict[int, int],
    min_cycle: int = 2,
    min_redivide: int | None = None,
) -> list[list[int]]:
    """`sum_{i in S} x_i <= 1` packing rows over the positive-weight events."""
    gap = min_cycle if min_redivide is None else max(int(min_cycle), int(min_redivide))
    sets: dict[tuple, list[int]] = {}

    for i, e in enumerate(evs):
        et = e["etype"]
        if et == "split":
            sets.setdefault(("g", e["g"]), []).append(i)
            for k, lab in e["children"]:
                if k == "new":
                    sets.setdefault(("child", lab), []).append(i)
            if e["t"] > mother_end.get(e["mother"], 10**9):
                sets.setdefault(("dead", e["mother"]), []).append(i)
        elif et == "clump":
            sets.setdefault(("g", e["g"]), []).append(i)
            for k, lab in e.get("children", ()):
                if k == "new":
                    sets.setdefault(("child", lab), []).append(i)
        elif et == "merge":
            sets.setdefault(("merge_in", int(e["child"]), int(e["t"])), []).append(i)
            for pk, ptm in e["parents"]:
                if pk != e["child"]:
                    sets.setdefault(("term_out", int(pk), int(ptm)), []).append(i)
        elif et == "stitch":
            sets.setdefault(("term_out", int(e["u1"]), int(e["tm"])), []).append(i)
            sets.setdefault(("child", int(e["u2"])), []).append(i)

    has_non_split = any(e["etype"] != "split" for e in evs)
    if has_non_split:
        for i, e in enumerate(evs):
            if e["etype"] == "split":
                me = mother_end.get(e["mother"], 10**9)
                if e["t"] > me:
                    sets.setdefault(("term_out", int(e["mother"]), int(me)), []).append(
                        i
                    )

    rows = [v for v in sets.values() if len(v) > 1]
    rows += _cut_rows_split_and_clump(evs, min_cycle)

    by_m: dict[int, list[int]] = {}
    for i, e in enumerate(evs):
        if e["etype"] == "split":
            by_m.setdefault(e["mother"], []).append(i)
    for ids in by_m.values():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                ea, eb = evs[ids[a]], evs[ids[b]]
                if ea["g"] != eb["g"] and abs(ea["t"] - eb["t"]) < gap:
                    rows.append([ids[a], ids[b]])

    cuts_by_lab: dict[int, list[tuple[int, int]]] = {}
    if has_non_split or any(
        sum(1 for k, _ in e.get("children", ()) if k == "cut") >= 2
        for e in evs
        if e["etype"] == "split"
    ):
        for i, e in enumerate(evs):
            if e["etype"] == "split":
                for k, lab in e["children"]:
                    if k == "cut":
                        cuts_by_lab.setdefault(lab, []).append((i, e["t"]))
        for lab, clist in cuts_by_lab.items():
            for m_idx in by_m.get(lab, ()):
                tm_div = evs[m_idx]["t"]
                for c_idx, t_cut in clist:
                    if c_idx != m_idx and abs(tm_div - t_cut) < min_cycle:
                        rows.append([c_idx, m_idx])

    merges_by_child: dict[int, list[tuple[int, int]]] = {}
    for i, e in enumerate(evs):
        if e["etype"] == "merge":
            merges_by_child.setdefault(int(e["child"]), []).append((i, int(e["t"])))
    if merges_by_child:
        new_claims_by_lab: dict[int, list[int]] = {}
        for j, e in enumerate(evs):
            if e["etype"] in ("split", "clump"):
                for k, lab in e.get("children", ()):
                    if k == "new":
                        new_claims_by_lab.setdefault(int(lab), []).append(j)
        for m_lab, mlist in merges_by_child.items():
            for a in range(len(mlist)):
                for b in range(a + 1, len(mlist)):
                    (ia, ta), (ib, tb) = mlist[a], mlist[b]
                    if ia != ib and abs(ta - tb) < min_cycle:
                        rows.append([ia, ib])
            for s_idx in by_m.get(m_lab, ()):
                ts = evs[s_idx]["t"]
                for m_idx, tm_in in mlist:
                    if abs(ts - tm_in) < min_cycle:
                        rows.append([m_idx, s_idx])
            for c_idx, t_cut in cuts_by_lab.get(m_lab, ()):
                for m_idx, tm_in in mlist:
                    if abs(t_cut - tm_in) < min_cycle:
                        rows.append([m_idx, c_idx])
            for n_idx in new_claims_by_lab.get(m_lab, ()):
                for m_idx, _tm_in in mlist:
                    rows.append([m_idx, n_idx])

    if has_non_split:
        rows = [sorted(set(r)) for r in rows if len(set(r)) > 1]
    return rows


def _greedy(evs: list[dict], rows: list[list[int]]) -> list[int]:
    member: dict[int, list[int]] = {}
    for r, ids in enumerate(rows):
        for i in ids:
            member.setdefault(i, []).append(r)
    used, pick = set(), []
    order = sorted(
        range(len(evs)),
        key=lambda i: (-evs[i]["w"], evs[i]["t"], evs[i].get("g", -1), i),
    )
    for i in order:
        rs = member.get(i, [])
        if any(r in used for r in rs):
            continue
        used.update(rs)
        pick.append(i)
    return pick


def _sort_key(e: dict) -> tuple:
    order_type = {"merge": 0, "stitch": 1, "clump": 2, "split": 3}.get(e["etype"], 4)
    return (
        int(e["t"]),
        order_type,
        int(e.get("mother", e.get("child", e.get("u1", 0)))),
    )


def solve_dag_milp(
    events: list[dict],
    mother_end: dict[int, int],
    min_cycle: int = 2,
    solver: str = "milp",
    time_limit: float = 60.0,
    min_redivide: int | None = None,
) -> tuple[list[dict], dict]:
    """Pack the positive-weight events: `scipy.optimize.milp` only for `solver == "milp"`, else `_greedy`."""
    evs = [e for e in events if e["w"] > 0]
    info: dict = {"n_positive": len(evs)}
    if not evs:
        info["solver"] = solver if solver == "greedy" else "milp"
        info["n_chosen"] = 0
        info["by_type"] = {}
        return [], info

    rows = build_constraint_sets(evs, mother_end, min_cycle, min_redivide)
    pick = None
    if solver == "milp":
        try:
            from scipy.optimize import Bounds, LinearConstraint
            from scipy.optimize import milp as _milp
            from scipy.sparse import csr_matrix
        except Exception:  # noqa: BLE001
            _milp = None
        if _milp is None:
            info["solver"] = "greedy(fallback: scipy.optimize.milp unavailable)"
        else:
            n = len(evs)
            if rows:
                data = [1.0] * sum(len(r) for r in rows)
                ri = [k for k, r in enumerate(rows) for _ in r]
                ci = [i for r in rows for i in r]
                A_mat = csr_matrix((data, (ri, ci)), shape=(len(rows), n))
                cons = [LinearConstraint(A_mat, -np.inf, 1.0)]
            else:
                cons = []
            res = _milp(
                c=-np.array([e["w"] for e in evs], dtype=np.float64),
                integrality=np.ones(n),
                bounds=Bounds(0, 1),
                constraints=cons,
                options={"time_limit": time_limit},
            )
            if res.status in (0, 1) and res.x is not None:
                pick = [i for i in range(n) if res.x[i] > 0.5]
                info["solver"] = "milp" if res.status == 0 else "milp(time_limit)"
            else:
                info["solver"] = f"greedy(fallback: milp status {res.status})"
    else:
        info["solver"] = "greedy"

    if pick is None:
        pick = _greedy(evs, rows)

    chosen_set = set(pick)
    for r in rows:
        assert sum(i in chosen_set for i in r) <= 1, ("constraint violated", r)

    chosen = [evs[i] for i in sorted(pick, key=lambda i: _sort_key(evs[i]))]
    by_type: dict[str, int] = {}
    for e in chosen:
        by_type[e["etype"]] = by_type.get(e["etype"], 0) + 1
    info["n_chosen"] = len(chosen)
    info["by_type"] = by_type
    return chosen, info


def apply_dag_events(stats: dict, chosen: list[dict]) -> tuple[TrackEventDAG, dict]:
    """Build the `TrackEventDAG` of the chosen events (validation only; `dag_schema.apply_dag_events`)."""
    dag = TrackEventDAG(stats)
    by_base: dict[int, list[int]] = {int(lb): [int(lb)] for lb in stats}
    out_deg: dict[int, int] = {}
    skipped: dict[str, int] = {}
    applied_by_type: dict[str, int] = {}

    def seg_holding(base: int, frame: int) -> int | None:
        return next(
            (
                sid
                for sid in by_base.get(base, ())
                if dag.segs[sid]["b"] <= frame <= dag.segs[sid]["e"]
            ),
            None,
        )

    def skip(why: str):
        skipped[why] = skipped.get(why, 0) + 1

    for ev in sorted(chosen, key=_sort_key):
        et = ev["etype"]
        if et == "split":
            m, t = int(ev["mother"]), int(ev["t"])
            tm = min(t - 1, int(stats[m]["e"]))
            sid = seg_holding(m, tm)
            if sid is None:
                skip("split_mother_missing")
                continue
            if out_deg.get(sid, 0) > 0:
                skip("split_mother_already_used")
                continue
            seg = dag.segs[sid]
            alive = seg["b"] < t <= seg["e"]
            if any(k == "self" for k, _ in ev["children"]) and not alive:
                skip("split_self_dead")
                continue
            news = [lab for k, lab in ev["children"] if k == "new"]
            if any(
                lab not in dag.segs
                or dag.segs[lab]["b"] != t
                or len(dag.segs[lab]["parents"]) > 0
                for lab in news
            ):
                skip("split_new_not_free")
                continue
            cut_segs = {}
            for k, lab in ev["children"]:
                if k == "cut":
                    cut_segs[lab] = seg_holding(lab, t)
            if any(
                cs is None or not (dag.segs[cs]["b"] < t <= dag.segs[cs]["e"])
                for cs in cut_segs.values()
            ):
                skip("split_cut_not_alive")
                continue

            tail = dag.cut(sid, t) if alive else None
            if tail is not None:
                by_base[seg["base"]].append(tail)
            cut_tail = {}
            for lab, cs in cut_segs.items():
                cut_tail[lab] = dag.cut(cs, t)
                by_base[lab].append(cut_tail[lab])

            kids = [
                tail if k == "self" else cut_tail[lab] if k == "cut" else lab
                for k, lab in ev["children"]
            ]
            if tail is not None and tail not in kids:
                dag.segs[tail]["parents"] = []
            for k_sid in kids:
                dag.segs[k_sid]["parents"] = [sid]
                dag.segs[k_sid]["event_type"] = "split"
                dag.segs[k_sid]["confidence"] = float(ev.get("prob", 0.0))
            out_deg[sid] = len(kids)
            applied_by_type["split"] = applied_by_type.get("split", 0) + 1
            dag.hyperedges.append(
                {
                    "etype": "split",
                    "t": t,
                    "parent_segs": [sid],
                    "child_segs": kids,
                    "base_mother": m,
                    "confidence": float(ev.get("prob", 0.0)),
                    "w": float(ev["w"]),
                }
            )

        elif et == "merge":
            c_base, t = int(ev["child"]), int(ev["t"])
            c_sid = seg_holding(c_base, t)
            if c_sid is None:
                skip("merge_child_missing")
                continue
            is_continuing = dag.segs[c_sid]["b"] < t <= dag.segs[c_sid]["e"]
            if not is_continuing and not (
                dag.segs[c_sid]["b"] == t and not dag.segs[c_sid]["parents"]
            ):
                skip("merge_target_already_parented")
                continue
            p_sids = []
            ok = True
            for p_base, p_tm in ev["parents"]:
                ps = seg_holding(int(p_base), int(p_tm))
                if ps is None or out_deg.get(ps, 0) > 0:
                    ok = False
                    break
                if ps == c_sid:
                    if not (is_continuing and int(p_tm) == t - 1):
                        ok = False
                        break
                elif dag.segs[ps]["e"] >= t:
                    ok = False
                    break
                p_sids.append(ps)
            if not ok or len(set(p_sids)) != 2:
                skip("merge_parents_invalid")
                continue
            if is_continuing:
                c_tail = dag.cut(c_sid, t)
                by_base[c_base].append(c_tail)
                target_sid = c_tail
            else:
                target_sid = c_sid
            dag.segs[target_sid]["parents"] = p_sids
            dag.segs[target_sid]["event_type"] = ev.get("merge_subtype", "merge")
            dag.segs[target_sid]["confidence"] = float(ev.get("prob", 0.0))
            for ps in p_sids:
                out_deg[ps] = out_deg.get(ps, 0) + 1
            applied_by_type["merge"] = applied_by_type.get("merge", 0) + 1
            dag.hyperedges.append(
                {
                    "etype": "merge",
                    "subtype": ev.get("merge_subtype", "merge"),
                    "t": t,
                    "parent_segs": p_sids,
                    "child_segs": [target_sid],
                    "confidence": float(ev.get("prob", 0.0)),
                    "w": float(ev["w"]),
                }
            )

        elif et == "clump":
            applied_by_type["clump"] = applied_by_type.get("clump", 0) + 1
            dag.hyperedges.append(
                {
                    "etype": "clump",
                    "t_in": int(ev.get("t_in", ev["t"] - 1)),
                    "t_out": int(ev["t"]),
                    "clump_base": int(ev["mother"]),
                    "in_parent": ev.get("in_parent"),
                    "out_children": [
                        (k, int(lab)) for k, lab in ev.get("children", ())
                    ],
                    "confidence": float(ev.get("prob", 0.0)),
                    "w": float(ev["w"]),
                }
            )

        elif et == "stitch":
            u1, tm, u2, t = int(ev["u1"]), int(ev["tm"]), int(ev["u2"]), int(ev["t"])
            s1 = seg_holding(u1, tm)
            s2 = seg_holding(u2, t)
            if (
                s1 is None
                or s2 is None
                or dag.segs[s1]["e"] >= t
                or dag.segs[s2]["b"] != t
                or dag.segs[s2]["parents"]
                or out_deg.get(s1, 0) > 0
            ):
                skip("stitch_invalid")
                continue
            dag.segs[s2]["parents"] = [s1]
            dag.segs[s2]["event_type"] = "stitch"
            dag.segs[s2]["confidence"] = float(ev.get("prob", 0.0))
            out_deg[s1] = 1
            applied_by_type["stitch"] = applied_by_type.get("stitch", 0) + 1
            dag.hyperedges.append(
                {
                    "etype": "stitch",
                    "t": t,
                    "parent_segs": [s1],
                    "child_segs": [s2],
                    "confidence": float(ev.get("prob", 0.0)),
                    "w": float(ev["w"]),
                }
            )

    return dag, {"applied_by_type": applied_by_type, "skipped": skipped}


def check_dag(dag: TrackEventDAG, stats: dict) -> list[str]:
    """TrackEventDAG invariants (degrees, causality, coverage); `dag_schema.check_dag`."""
    v: list[str] = []
    kids: dict[int, int] = {}
    for sid, s in dag.segs.items():
        pars = s["parents"]
        if len(pars) > 2:
            v.append(f"seg {sid}: in-degree {len(pars)} > 2")
        if len(set(pars)) != len(pars):
            v.append(f"seg {sid}: duplicate parent ids {pars}")
        for p in pars:
            kids[p] = kids.get(p, 0) + 1
            if p not in dag.segs:
                v.append(f"seg {sid}: missing parent {p}")
            elif dag.segs[p]["e"] >= s["b"]:
                v.append(
                    f"seg {sid} starts at {s['b']} but parent {p} ends at {dag.segs[p]['e']}"
                )
    for p, n in kids.items():
        if n > 2:
            v.append(f"seg {p}: out-degree {n} > 2")
    by_base: dict[int, list[tuple[int, int]]] = {}
    for s in dag.segs.values():
        by_base.setdefault(s["base"], []).append((s["b"], s["e"]))
    for base, st in stats.items():
        cover = sorted(by_base.get(base, ()))
        frames = [t for b, e in cover for t in range(b, e + 1)]
        if frames != list(range(int(st["b"]), int(st["e"]) + 1)):
            v.append(f"base {base}: frames not owned exactly once")
    return v


def build_dag_events_schema(
    cand: dict,
    logits: dict,
    bias_split: float,
    bias_clump: float | None = None,
    include_merges: bool = False,
    bias_merge: float = 0.5,
) -> list[dict]:
    """Positive-weight `split` / `clump` (optional `merge`) hyperedges; `w = logit - null - bias`."""
    if bias_clump is None:
        bias_clump = bias_split

    nl = logits["null_logit"]
    pl = logits["pair_logit"]
    cl = logits.get("clump_logit", np.zeros(0, np.float32))
    ml = logits.get("merge_logit", np.zeros((0, 3), np.float32))

    P = len(pl)
    C_n = len(cl)
    M_n = len(ml)

    p_grp = cand["pair_group"]
    c_grp = cand["clump_meta"][:, 0] if C_n > 0 else np.zeros(0, np.int64)
    lse = nl.astype(np.float64).copy()
    if P > 0 or C_n > 0:
        by_g_vals: dict[int, list[float]] = defaultdict(list)
        for pi in range(P):
            by_g_vals[int(p_grp[pi])].append(float(pl[pi]))
        for ci in range(C_n):
            by_g_vals[int(c_grp[ci])].append(float(cl[ci]))
        for g, vals in by_g_vals.items():
            arr = np.array([float(nl[g]), *vals], dtype=np.float64)
            m_max = float(arr.max())
            lse[g] = m_max + float(np.log(np.exp(arr - m_max).sum()))

    evs: list[dict] = []
    for pi in range(P):
        g = int(p_grp[pi])
        w = float(pl[pi] - nl[g] - bias_split)
        if w <= 0.0:
            continue
        m, t, _tm = (int(x) for x in cand["group_meta"][g])
        i1, i2 = int(cand["pair_idx"][pi, 0]), int(cand["pair_idx"][pi, 1])
        kids = [
            (KIND[int(cand["opt_meta"][i1, 1])], int(cand["opt_meta"][i1, 2])),
            (KIND[int(cand["opt_meta"][i2, 1])], int(cand["opt_meta"][i2, 2])),
        ]
        evs.append(
            {
                "etype": "split",
                "g": g,
                "p": pi,
                "mother": m,
                "t": t,
                "children": kids,
                "w": w,
                "prob": float(np.exp(float(pl[pi]) - lse[g])),
                "is_base": bool(cand["pair_is_base"][pi]),
            }
        )

    for ci in range(C_n):
        g_out, p_out, m_in_idx, _dt = (int(x) for x in cand["clump_meta"][ci])
        w = float(cl[ci] - nl[g_out] - bias_clump)
        if w <= 0.0:
            continue
        m, t, _tm = (int(x) for x in cand["group_meta"][g_out])
        i1, i2 = int(cand["pair_idx"][p_out, 0]), int(cand["pair_idx"][p_out, 1])
        kids = [
            (KIND[int(cand["opt_meta"][i1, 1])], int(cand["opt_meta"][i1, 2])),
            (KIND[int(cand["opt_meta"][i2, 1])], int(cand["opt_meta"][i2, 2])),
        ]
        in_par, t_in_prev, t_in = None, None, t - 1
        if m_in_idx >= 0:
            c_m, t_m, p1_m, tm1_m, p2_m, tm2_m = (
                int(x) for x in cand["merge_meta"][m_in_idx]
            )
            t_in = t_m
            if p2_m != c_m:
                in_par, t_in_prev = p2_m, tm2_m
            elif p1_m != c_m:
                in_par, t_in_prev = p1_m, tm1_m
        evs.append(
            {
                "etype": "clump",
                "g": g_out,
                "c": ci,
                "p_out": p_out,
                "mother": m,
                "t": t,
                "t_in": t_in,
                "in_parent": in_par,
                "t_in_prev": t_in_prev,
                "children": kids,
                "w": w,
                "prob": float(np.exp(float(cl[ci]) - lse[g_out])),
            }
        )

    if include_merges and M_n > 0:
        for mi in range(M_n):
            z0, z1, z2 = float(ml[mi, 0]), float(ml[mi, 1]), float(ml[mi, 2])
            z_pos = max(z1, z2) + float(np.log1p(np.exp(-abs(z1 - z2))))
            w = z_pos - z0 - bias_merge
            if w <= 0.0:
                continue
            c_lab, t, p1, tm1, p2, tm2 = (int(x) for x in cand["merge_meta"][mi])
            subtype = "multicell_merge" if z1 >= z2 else "absorb_merge"
            z_max = max(z0, z1, z2)
            denom = np.exp(z0 - z_max) + np.exp(z1 - z_max) + np.exp(z2 - z_max)
            prob_m = float((np.exp(z1 - z_max) + np.exp(z2 - z_max)) / denom)
            evs.append(
                {
                    "etype": "merge",
                    "m_idx": mi,
                    "child": c_lab,
                    "t": t,
                    "parents": [(p1, tm1), (p2, tm2)],
                    "subtype": subtype,
                    "w": w,
                    "prob": prob_m,
                }
            )

    return evs


# ---------------------------------------------------------------------------------------------- lindecode


def _base_index(lin: Lineage) -> dict:
    idx: dict[int, list[int]] = {}
    for k, s in lin.segs.items():
        idx.setdefault(s["base"], []).append(k)
    return idx


def apply_base_events(lin: Lineage, chosen: list[dict]) -> dict:
    """Apply chosen split events to `lin` in `(t, mother)` order (`lindecode.apply_base_events`)."""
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
        cut_segs = {}
        for k, lab in ev["children"]:
            if k == "cut":
                cs = next(
                    (
                        x
                        for x in by_base.get(lab, ())
                        if lin.segs[x]["b"] <= t <= lin.segs[x]["e"]
                    ),
                    None,
                )
                cut_segs[lab] = cs
        if any(cs is None or not lin.segs[cs]["b"] < t for cs in cut_segs.values()):
            skip("cut_child_not_alive_at_t")
            continue
        tail = lin.cut(sid, t) if alive else None
        if tail is not None:
            by_base[seg["base"]].append(tail)
        cut_tail = {}
        for lab, cs in cut_segs.items():
            cut_tail[lab] = lin.cut(cs, t)
            by_base[lab].append(cut_tail[lab])
        kids = [
            tail if k == "self" else cut_tail[lab] if k == "cut" else lab
            for k, lab in ev["children"]
        ]
        if tail is not None and tail not in kids:
            lin.segs[tail]["parent"] = 0
        for k in kids:
            lin.segs[k]["parent"] = sid
        parents.add(sid)
        applied += 1
    return {"applied": applied, "skipped": skipped}


def check_lineage(lin: Lineage, stats: dict) -> list[str]:
    """CTC forest checks: parent ends before the child starts, <= 2 children, coverage."""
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


def project_to_ctc_lineage(stats: dict, chosen: list[dict]):
    """Chosen hyperedges -> a legal CTC forest: only the `split` events are applied (`dag_schema`)."""
    lin = Lineage(stats)
    split_chosen = [e for e in chosen if e["etype"] == "split"]
    apply_info = apply_base_events(lin, split_chosen)
    if apply_info["skipped"]:
        raise RuntimeError(
            f"project_to_ctc_lineage skipped split events: {apply_info['skipped']}"
        )
    bad = check_lineage(lin, stats)
    if bad:
        raise RuntimeError(
            f"project_to_ctc_lineage produced illegal CTC lineage: {bad[:5]}"
        )
    return lin, split_chosen, apply_info


# ---------------------------------------------------------------------------------------------- decode


def decode(
    cands: dict, logits: dict, stats: dict, dcfg: dict, bias_split: float | None = None
) -> dict:
    """Logits -> chosen events -> `Lineage` (port of `linchallenge.p4_decode` + the l141 `check_lineage`).

    `dcfg` is the `decode` block of `lineage_p5.json` (`min_cycle`, `solver`, `time_limit`,
    `bias_clump`, `event_bias`); `bias_split` None = `dcfg["event_bias"]` (default 0.0), as
    `l141_challenge.lineage`. Merges are not decoded (`include_merges=False`).

    Returns `{"lin": Lineage, "split_chosen", "chosen", "milp_info", "apply_info", "dag_info",
    "check_dag", "bias", "bias_clump"}`. Raises `RuntimeError` when the DAG or the lineage is illegal."""
    if bias_split is None:
        bias_split = float(dcfg.get("event_bias", 0.0))
    bias_split = float(bias_split)
    bias_clump = float(dcfg.get("bias_clump", 0.0))
    evs = build_dag_events_schema(
        cands,
        logits,
        bias_split=bias_split,
        bias_clump=bias_clump,
        include_merges=False,
    )
    chosen, info = solve_dag_milp(
        evs,
        {k: int(v["e"]) for k, v in stats.items()},
        min_cycle=int(dcfg["min_cycle"]),
        solver=str(dcfg.get("solver", "highs")),
        time_limit=float(dcfg.get("time_limit", 60.0)),
    )
    dag, dag_info = apply_dag_events(stats, chosen)
    if dag_info["skipped"]:
        raise RuntimeError(f"apply_dag_events skipped events: {dag_info['skipped']}")
    bad_dag = check_dag(dag, stats)
    if bad_dag:
        raise RuntimeError(f"illegal TrackEventDAG ({len(bad_dag)}): {bad_dag[:5]}")
    lin, split_chosen, apply_info = project_to_ctc_lineage(stats, chosen)
    bad_lin = check_lineage(lin, stats)
    if bad_lin:
        raise RuntimeError(f"check_lineage FAIL ({len(bad_lin)}): {bad_lin[:5]}")
    return {
        "lin": lin,
        "split_chosen": split_chosen,
        "chosen": chosen,
        "milp_info": info,
        "apply_info": apply_info,
        "dag_info": dag_info,
        "check_dag": bad_dag,
        "bias": bias_split,
        "bias_clump": bias_clump,
    }
