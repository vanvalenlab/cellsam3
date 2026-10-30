# Point prompts for `track_video` — design

Approved 2026-10-29 (chat). Branch `track-point-prompts`, from `deploy-latest-model` at
`0d129e0` (after PR #10). Two PRs into `deploy-latest-model`:

- **PR 1, click-only:** track only the cells that the user clicks.
- **PR 2, text plus clicks:** the normal text-prompt tracking, plus the clicked cells. A
  clicked cell that the detector missed is added. A clicked cell that the detector found
  replaces the automatic track on the frames where both are present.

## Intent

Today the tracker takes one text prompt (`"wholecell"` or `"nuclear"`) and tracks every cell
that the detector finds. A user cannot say "track this cell". A user cannot add a cell that
the detector missed. The SAM 3.1 model under the pipeline accepts point prompts per object,
but no part of `cellsam3` sends them.

The user gives all clicks before the run (batch). The user ruled on 2026-10-29 that quick
re-runs after one changed click are not needed.

## Goals

1. `track_video(demo, frames, points=P, ...)` tracks each clicked cell through the movie,
   forward from its first click and backward to frame 0, on frames of any size (all windows).
2. The output keeps the user's cell ids traceable: `result.prompt_labels` maps each cell id to
   its CTC labels.
3. The same GPU fit and out-of-memory recovery as the text path.
4. The CLI takes the clicks as a CSV file: `--points FILE.csv` on `track` and `track-movie`.
5. PR 2: `detect=True` adds the clicked cells to the normal text-prompt result.
6. Verified once on the real model, on this cluster, on `Fluo-N2DL-HeLa/01` against its GT.

## Non-goals

- An interactive session (click, look, click again on a live state). That needs a stateful
  session that keeps every frame of one window in memory. It is a different design.
- Box prompts and mask prompts.
- Daughter cells in click-only mode. The partial pass creates no new objects, so a clicked
  cell that divides keeps one id, and the lineage step finds no parent links.
- A diameter estimate from the clicks. The diameter comes from the frames, as today.
- Any change to the result when `points` is not given.

## Anti-goals

- A changed result for runs without points. `tests/test_tracking_parity.py` (the golden
  tracking fixture) must pass unchanged on every commit.
- Two of the user's cells merged into one track. Click-only mode never joins two cell ids.
- A silent drop. A click that cannot be used (out of range, no window, pool full) raises
  `ValueError` and names the click. A cell that the tracker loses is listed in the report.

## Evidence from the code (read 2026-10-29)

SAM 3.1 at `/opt/sam3` in `cellsam3_b300.sif`:

- `Sam3MultiplexTrackingWithInteractivity.add_prompt` (`sam3/model/sam3_multiplex_tracking.py:2686`)
  sends `points=`, `point_labels=`, `obj_id=` to `add_sam2_new_points` (`:2740`). Points and
  text in one call are refused. `rel_coordinates=True` (the default): points are `[x, y]`
  divided by the image size (to be confirmed in Step 0).
- A new object gets its own tracker state (`_init_new_sam2_state`, batched mode,
  `per_obj_inference=False`). A second click on the same `obj_id` before propagation is a
  refinement of the same state (`use_stateless_refinement=False`, the default), so one cell
  can have anchors on several frames.
- `propagate_in_video` (`:2290`) reads the action history (`:2532`). After clicks it runs a
  "partial" pass: the tracker only, for the clicked objects, merged with any cached detector
  output. Each frame still runs `run_backbone_and_detection` (`_prepare_backbone_feats`,
  `:2667`). `_build_sam2_output` (`:1241`) returns `{}` for a frame that has no entry in
  `cached_frame_outputs`, and so drops the clicked masks on that frame. SAM 3.1's own flow
  always runs a full text pass first, which fills that cache. Step 0 run 1 showed the effect:
  masks on the click frame only.
- `build_model` returns `predictor.model`, which is this class (`cellsam3/video/model.py`).
  The detector checkpoint `ckpt_final_step03500.pt` is a full state dict, loaded strict over
  the whole model, and it holds fine-tuned `tracker.model.*` weights (`deploy_manifest.json`).
  So the tracker that follows the clicks is the cell-trained tracker.

`cellsam3`:

- One SAM 3.1 video per window (`windowtrack.track_window`), windows from `plan_windows`
  with overlap more than one cell diameter (`window.py:18`, `:103`). Windows are stitched by
  pixel agreement (`stitch.py`) and assembled per frame by interiority (`assemble.py`).
- `assemble_labels` joins different ids across short gaps (`bridge_gaps`) and fills every gap
  inside one id with the previous mask, then renumbers labels by global id.

## Step 0 — GPU spike (before any code)

Throwaway script on one H200: `/resnick/scratch/xwang3/claude-tmp/pp_spike/spike.py`, one
window of HeLa/01 with the most clickable cells. Questions:

- R1: clicks on a fresh state with no text prompt: does `add_prompt` and propagation run?
- R2: a partial pass with no full pass first: does it yield masks?
- XY: point order `[x, y]` or `[y, x]`.
- BW: a click on frame 45, then `reverse=True`: do frames 0-44 get masks?
- MF: clicks on frame 0 and frame 40 for the same cells before one propagation.
- Q: per-cell quality against GT, and against text-mode tracking of the same cells.

Results: see "Step 0 results" at the end. If R1 or R2 fails, the fallback is a text seed,
then clicks on the same state; the design then changes and goes back to the user.

## Part 1 — click-only (PR 1)

### Input

`points`: array-like `(N, 5)` of `(cell, t, y, x, label)`, or `(N, 4)` with label 1.

- `cell`: integer >= 1, the user's id for the cell.
- `t`: frame index, `0 <= t < T` (after `limit_frames`).
- `y`, `x`: native pixels, `0 <= y < H`, `0 <= x < W`. Floats are allowed.
- `label`: 1 = the point is on the cell, 0 = the point is not on the cell.
- Each frame on which a cell has clicks needs at least one positive click for that cell: a
  negative click refines a positive one on the same frame (SAM 3.1 cannot start an object from
  negative points only). A cell can have several clicks on one frame and clicks on several
  frames.

`cellsam3/video/prompts.py`, `validate_points(points, n_frames, shape) -> np.ndarray` checks
all of this and raises `ValueError` that names the first bad row.

`cellsam3/io.py`, `read_points(path) -> np.ndarray`: a CSV with the header
`cell,frame,y,x[,label]`.

### API

```python
result = track_video(demo, frames, points=P, cell_diameter=23.3)
result.labels          # only the clicked cells
result.prompt_labels   # {cell id: [CTC labels]}, in time order
result.report["prompts"]
```

- `text_prompt` is needed only when the diameter is estimated (the estimate uses the text
  detector). With `cell_diameter` or a preset diameter, click-only mode does not need it.
- `points=None` is today's path, byte for byte.

### Routing clicks to windows (`prompts.route`)

The window plan does not change (`plan_windows`). For each cell and each frame on which the
cell has clicks, the clicks go to every window in which all of that frame's clicks for the
cell are at least `d_native / 2` from a seam. A window edge on the frame border is not a seam
(the rule of `window.interiority`). Because the overlap is more than one diameter, a single
click always has a window. If no window holds all the clicks of one frame (the clicks are far
apart), the clicks go to the window where the smallest seam distance is largest, and the
report records it.

A window gets a cell if it got at least one of the cell's click frames. Window coordinates:
`[(x - w.x) / side, (y - w.y) / side]` (order per Step 0), for the `side x side` window
image that `windowtrack` already builds (zero-padded past the frame).

Windows without clicks are not tracked.

### Tracking one window (`windowtrack.track_window_points`)

Returns a normal `Shard`. Local id `k` is the `k`-th cell of the window (by cell id);
`local_to_obj` holds the cell ids, and the SAM 3 object id is the cell id. `run_sequence`
numbers the cells 1..N (in sorted order of the user's ids) before it tracks, so the windows,
canvases and SAM 3 object ids hold these numbers; the report maps them back to the user's
ids. (Final review: ids >= 2^31 wrapped in the int32 canvases and could merge two cells.)

Two sweeps, the same routine:

- **Forward sweep** over frames `0 .. T-1`. Seeds: every click of every cell. Output kept for
  each cell on frames at or after its first click.
- **Reverse sweep** over the time-reversed frame list (`pils[::-1]`). Seeds: each cell's clicks
  on its first click frame, only for cells whose first click is after frame 0. Output kept for
  each cell on frames before its first click. No reverse sweep when every first click is on
  frame 0.

My call: the reversed frame list, not `reverse=True`. Then both directions are one forward
routine, and the chunk logic below exists once. Step 0 gave the same result for both.

One sweep, in segments of `L` frames (`L = chunk_frames`, or the whole sweep when
`chunk_frames` is 0). Consecutive segments share one frame:

1. A segment that starts at frame `a` gets a fresh state (`init_state` on its frames). Before
   any click, every frame of the state gets an empty entry in `cached_frame_outputs`
   (`setdefault(f, {})`). Without it the pass yields no masks after the click frame (Step 0).
   This one line is the only change to SAM 3.1 state that the design needs.
2. Its seeds: the user clicks inside the segment, plus a carried seed at frame `a` for each
   cell that the previous segment still had on frame `a`. A carried seed is one positive click
   at the pixel of that mask farthest from its edge (distance transform), same cell id.
3. Seeds are grouped by the frame of each cell's first seed in the segment. Each group gets
   its own fresh state and one forward pass from that frame to the segment end. All seeds of
   the group's cells (also on later frames in the segment) are added before the pass. My call:
   a fresh state per group. It avoids the action-history rules of the partial pass and keeps
   the cached outputs of other groups out of memory. Typical use (all clicks on one frame) is
   one pass.
4. Each yielded frame writes only the group's cells into the window label volume; the shared
   frame `a` keeps the previous segment's masks. `cached_frame_outputs` is pruned as in
   `track_window`.
5. A cell whose mask is empty on a frame is "lost" there: the report records the first such
   frame per pass. A cell lost on the segment's last frame gets no carried seed. Inside a pass,
   the tracker keeps the object, so it can find the cell again after a gap; then the cell is
   written and carried again. A later user click also starts it again. (Ruling 2026-10-29,
   Task 2 review: the code allows the model to find a cell again; the real-model gate records
   how often it happens.)

Masks of two cells that overlap: the cell written later wins, in cell-id order; the overlap
pixels are counted in `Shard.overlap_pixels`, as today.

`init_trail` records each pass: sweep, segment, group frame, cells, cells lost.

More cells in one window than `max_num_objects` raises `ValueError` that names the window and
the pool.

### Sequence (`sequence.run_sequence(..., points=None)`)

With points: plan, route, track the windows with clicks, and assemble. No stitch step: the
global id of local id `k` in any window is its cell id (`labels_map[(shard, k)] = cell`).
`assemble` picks, per frame, the window where the cell is most interior, as today.

`assemble` in click-only mode runs with `min_area=0` and `min_area_canvas=0`. My call: a
clicked cell is never dropped for its size (anti-goal: a silent drop).

`assemble_labels` in click-only mode (new keyword arguments, defaults keep today's
behaviour):

- No joins between different ids (`bridge_max_gap=0` for this call).
- A gap inside one cell longer than `bridge_max_gap` frames is not filled. It splits the cell
  into two labels. My call: holding a lost cell's last mask until a later click is not real.
- It returns, per global id, the labels it wrote, for `prompt_labels`.

The GPU fit (`fit.fit_config`), the OOM retry (`_track_window_with_retry`, generalised to
take the window function) and the store guard work as for the text path. The spike records
the peak per window for click passes; if it is far from the text estimate, the builder adds
a separate estimate.

### Report

`report["prompts"]`: number of cells and clicks; per cell: windows, first click, frames with
a mask, frames where it was lost, CTC labels; per window: the `init_trail` passes. The routing
fallback cases (clicks far apart) are listed.

### Lineage

Lineage runs on the label volume as today, if a checkpoint is given. In click-only mode it
finds no parents (no new tracks start after division). The docs say so.

### CLI

`--points FILE.csv` on `cellsam3 track` and `cellsam3 track-movie`. In click-only mode
`--prompt` is needed only when `--diameter` is not given. `--detect` comes in PR 2.

### Tests (PR 1)

`tests/test_tracking_fakes.py`: the `FakeDemo` accepts `points=`/`point_labels=`/`obj_id=`
and tracks a scripted mask per clicked object (it maps PIL images to frame numbers, so a
reversed list works). New tests:

- `validate_points` and `read_points`: each error, the `(N, 4)` form.
- Routing: window choice near seams and at frame borders, the far-apart fallback, the
  coordinate formula and order.
- Forward sweep, reverse sweep, a cell clicked on frame 0 and frame 40, a lost cell.
- Segments: the carried seed point, the shared frame, ids across segments.
- Ids in the output: `prompt_labels`, no join of two cells, a split on a long gap.
- `track_video(points=...)` end to end on the fake; `text_prompt` rules.
- The parity test and the full suite stay green.

### Real-model gate (PR 1)

One H200 job, HeLa/01 (92 frames, 700 x 1100, `--diameter 23.3`, all windows):

1. Click-only, one click at the interior point of every GT cell alive on frame 0.
2. The same with `chunk_frames=32` (carried seeds).
3. Clicks on frame 45 only, for cells alive from before frame 35 to after frame 55 (reverse
   sweep).

Measures per run, against `01_GT/TRA` (identity) and `01_ST/SEG` (masks), as in the spike: per
cell, the fraction of its GT frames where its mask covers at least half of its TRA marker;
the median IoU with its ST mask on those frames; and the same numbers for text-mode tracking
of the same cells. Gate: runs 1-3 complete; every clicked cell has at least one label in
`prompt_labels`; median frame-0 IoU >= 0.7 in runs 1 and 3 (in run 3, frame 0 is reached only
by the backward sweep, over the cells alive on frame 0); run 1 median per-cell fraction >= 0.5
(a floor, not a quality bar: it fails when tracking stops after the click frame, which Step 0
saw at 0.01-0.07); run 2 within 0.05 of run 1 on the median fraction; no two cells merged,
checked on pixels: no output label on a frame covers at least half of the TRA markers of two
clicked cells. The quality against text mode is recorded, not gated. (Gate checks amended
2026-10-29 after the final review showed that the first version could not fail.) Results go to
`docs/superpowers/specs/2026-10-29-point-prompt-runs/`.

## Part 2 — text plus clicks (PR 2)

`track_video(..., points=P, detect=True)` (CLI `--detect`). `text_prompt` is required. Default
`detect=False`, so PR 2 does not change PR 1 results.

Design change 2026-10-29 (user decision, after the PR 2 final review): the clicks merge onto
the FINISHED text-only result. The text path runs to its final labels exactly as text-only
mode does (its own bridging and gap fill); after the merge no bridging runs. So bridging never
sees a merge drop or split (two earlier fix waves found bridges that put two cells in one
label), a text history the text path joined by a bridge is one label before the click, and
every text track that no click touches is unchanged by construction.

1. Run the text path to its final labels: shards, stitch, `assemble`, `assemble_labels` with
   the text path's bridging and fill, exactly as `points=None` (no lineage yet) -> a text label
   volume. The "auto tracks" of step 3 are these final text labels.
2. Run the click path (Part 1) -> click canvases, cell ids, with the forward sweep only. The
   frames before a cell's first click come from the text path. (Ruling 2026-10-29, Task 8
   review: in detect mode the clicked cells are mostly cells the detector misses, often just
   born; a backward sweep from a newborn cell follows it into its mother before the division,
   and the merge then replaces the mother's text track with the daughter's id. For a cell
   clicked on its first missed frame, the frames before the click are covered by the text path
   anyway. To cover earlier frames of a cell the detector also missed there, click it on an
   earlier frame.)
3. Merge per frame, before `assemble_labels`:
   - Each clicked cell has at most one matched auto track per frame, and each auto track
     matches at most one cell (one to one). The match of cell `c` on frame `t`: the auto
     track that was its match on frame `t - 1`, while the clicked mask covers at least half of
     it (also when the IoU falls because the clicked mask grew over a neighbour); else, on a
     frame where the cell has a positive click, the text label under a positive click point
     that no other cell has matched (the user pointed at it: a badly segmented or too small
     text mask of the clicked cell is still that cell); else the auto track with the best
     IoU >= `stitch_iou` that no other cell has matched. (Ruling 2026-10-29, PR 2 final review
     #2, I3: else a small text mask inside a clicked cell cut a ring out of it and the cell was
     reported as "not found by the detector".) A matched
     auto track is the same cell on that frame: its mask is dropped. Other auto tracks that
     the clicked mask touches are not dropped; they go to the clip rule below. A track handed
     over to a cell (below) counts as matched to that cell. (Rulings 2026-10-29, Task 6
     concern and review: else the clip rule cuts a cell off its own pixels, or the leak of a
     cell over a sister of the same size drops the sister.)
   - Clicked masks are pasted on top: their pixels win, with one exception. Where a clicked
     mask covers at least half of an auto mask that it did not match on that frame, that
     text label's whole run is at least 3 frames long (the merge reads finished text labels,
     so the run is known; ruling 2026-10-29, PR 2 final review #2, I2: "present on 3 earlier
     frames" left a new text label unprotected on its first 3 frames), and that auto mask is at least a
     quarter of the cell's size (the larger of the area of the cell's matched auto mask on that
     frame and half the clicked mask's area), the auto pixels stay and the clicked mask
     is clipped there: the clicked mask has grown over another cell. Each clip is counted.
     "An auto mask that it did not match" includes a text mask that ANOTHER clicked cell
     matched, but only when the clipping cell has a match of its own on that frame: the
     clipped pixels stay empty (they are the clipping cell's own clicked pixels, so the other
     cell's clicked mask does not hold them, and the matched text mask is dropped). (Ruling 2026-10-29, PR 2 final fix wave #2: else a leak painted over a
     sister whose text label the click point had given to her; the guard keeps the case "one
     text label holds two clicked cells" from losing the second cell.)
     (A detector fragment is smaller than that; a leak several times the cell's size still
     protects a neighbour.) (Ruling 2026-10-29: the PR 1 gate showed a clicked
     mask growing over a sister cell; without this rule PR 2 would paste the leak over the
     detector's correct track of the sister. This applies also to an auto track that was
     handed over to a clicked cell, see below.)
   - An auto track that loses frames this way and appears again later gets a new id from that
     frame, so one auto id never holds two cells.
   - Hand-over: when a clicked cell is lost (its last frame `e`), the auto track that matched
     it on frame `e` continues under the cell's id after `e`, until it ends. This applies at
     the start of every gap in the click track, not only after its last frame: during a gap
     the matched auto track carries the cell's id until the click track comes back (then the
     normal match rule applies) or the auto track ends. A hand-over also ends on a frame where
     the handed-over track matches (IoU >= `stitch_iou`) another clicked cell present on that
     frame: the auto track has switched to that cell, and the click is the authority; normal
     matching applies from that frame. "Matches" means the matching rule above gives the
     track to that other cell (its `t - 1` match is tried first, so a neighbour whose mask
     only grows over the handed-over track keeps its own match, and the hand-over continues).
     (Ruling 2026-10-29, Task 6 concern:
     else the cell shows under a new auto id during the gap.)
   - Auto ids are offset above the largest cell id.
4. Final assembly of the merged canvases: `assemble_labels` with NO bridging
   (`bridge_max_gap=0`). Adoption: the final text label that a clicked cell takes first (its
   first match) gives its frames before that match to the cell's id (a join before the fill),
   when that text label ends before the cell's first frame; else the cell stays split and the
   report says so. The report lists the adopted text label per cell. A gap inside a clicked cell
   is filled only when it is at most `bridge_max_gap` frames long, as in click-only mode (the
   per-id fill limit `fill_max_gap_ids`); text labels keep the unlimited fill. They are final
   CTC runs and a text label that returns after a drop already has a new id, so a text label
   has a gap only where a clicked mask hid all of it on some frame without matching it; the
   fill then holds it where no clicked pixel is. Lineage
   runs after this, as in the text path. The `no_bridge_ids` mechanism of the earlier version is
   removed (no bridging runs after the merge). (Earlier rulings 2026-10-29 kept for the record:
   adoption, from the PR 2 final review; the clicked cells' fill limit, from the Task 7 review.)

Memory: three label volumes on the host at the peak (`T x H x W x 4` bytes each: the text
labels, the click canvases, the merged output); the store guard counts them.

### Tests (PR 2)

Fake runs: a missed cell is added; a found cell is replaced on shared frames with no duplicate
mask; an auto track that switches to a neighbour is split; hand-over after a lost click; auto
tracks far from clicks are unchanged.

### Real-model gate (PR 2)

HeLa/01, one model load, the same scoring as PR 1 (TRA identity, ST masks, a label "covers" a
cell when it covers at least half of the cell's TRA marker). Runs: (0) text only; (A) text plus
clicks on the GT cells that the text run misses (a cell is missed on frame t when no text
label covers it; click each such cell once, on its first missed frame; if fewer than 3 are
missed on any frame, record that and use the 3 cells with the lowest text fraction instead)
and on 10 cells that the text run finds on frame 0; (B) text plus the PR 1 run-3 clicks (frame
45, the cells alive from before frame 35 to after frame 55), where click-only mode leaked.

Gate (amended 2026-10-29; the first version asked for two overlapping labels, which a label
image cannot hold):

- runs complete; every clicked cell has at least one label in `prompt_labels`;
- run A: every clicked missed cell is covered by its own label on its click frame;
- runs A and B: pixel merges (an output label on a frame that covers two GT cells, clicked or
  not) are no more than in run 0;
- run A: every run-0 track that no clicked cell's mask touches on any frame has the same masks
  in run A (matched one to one, IoU 1.0 on every frame; label numbers can differ).

Recorded, not gated: per clicked cell, the fraction of GT frames covered and the IoU, against
run 0 and against PR 1's click-only runs; the merge counters (`auto_dropped`, `auto_split`,
`handed_over`, `clipped`, `cells_added`); neighbour losses (cell-frames of unclicked GT cells
that run 0 covers and the run does not; frames where a clicked cell's label covers half of
another GT cell's marker, also outside the clicked cell's GT life); the merges in A and B that
are not in run 0 (the set, not only the count); a second text-only run as a determinism
control for the untouched-track check. The 10 found cells of run A exclude GT ancestors of the
missed cells. (Amended 2026-10-29 after the Task 8 review.)

## Docs

`docs/DEPLOYMENT.md`: a section "Track the cells you click" (API, CSV, CLI, what the report
says, limits: a cell that leaves every window that got its click is lost; each window tracks a
cell backward only from the cell's first click in that window, so when a later click goes
only to windows that also got an earlier click of the cell, the frames between the loss and
the later click stay empty (a later click in a new window fills them backward); no daughters
in click-only mode, and a clicked cell's track ends when it divides;
time grows with the number of clicked cells; one pass per distinct first-click frame;
labels are renumbered, so use `prompt_labels`). `README.md`: a three-line
example. ASD-STE100 style, as the existing docs.

## Constraints

- Python and tooling: `uv`; tests `uv run pytest`; lint `uv run ruff check . --fix` and
  `uv run ruff format .`.
- Real-model runs: `cellsam3_b300.sif`, H200 on the `gpu` partition (or a typed B300 on
  `vanvalen`), `--account=vanvalenlab`, job files and logs on `/resnick/scratch`.
- No change to the text path output (golden parity test).

## Left to the builder

- Names of private helpers and the exact report keys.
- How `assemble_labels` returns the per-id labels (a new return value or a stats entry).
- Whether the merge of PR 2 streams the auto canvases or keeps both volumes.

## Step 0 results

2026-10-29, one H200, `cellsam3_b300.sif`, code `0d129e0`. HeLa/01 window 18 (`y=406, x=0,
side=294`, 11 cells clickable on frame 0 at `d/2` from the edges). Files in
`2026-10-29-point-prompt-runs/`: `spike.py` and `spike.slurm` (the final script),
`spike_5677465_no_prefill.json` (job 5677465: the same steps on plain `init_state`, without
the reversed-list step), `spike_5677569.json` (job 5677569: with the empty cache entries).

| question | result |
|---|---|
| XY | `[x, y]`: median frame-0 IoU 0.954 against ST; `[y, x]`: 0.234 |
| R1 | clicks on a fresh state with no text prompt run; 11 of 11 masks on frame 0, median IoU 0.943 |
| R2, plain state (job 5677465) | the pass yields all 92 frames, but 0 objects on every frame after the click frame: `_build_sam2_output` drops them (see Evidence) |
| R2, empty cache entries (job 5677569) | masks on every frame; objects per frame at frames 0, 10, 20, 30: 11, 6, 4, 0 (the clicked GT cells divide by frame 30, and the tracker drops a cell when it divides) |
| Q, click-only from frame 0 | 10 of 11 cells correct on every frame of their GT life; median per-cell IoU 0.908 |
| Q, text mode, same cells | 10 of 11; median IoU 0.941. Per cell: 10 ties, text better on 1 (cell 186: both lose it at frame 10; text mode finds it again, 51 of 92 frames, the click track has 10) |
| BW, click on frame 45, `reverse=True` | frames 0-44: 9 of 9 cells correct on every frame, median IoU 0.84 |
| BW, reversed frame list (the design) | frames 0-44: 9 of 9 correct, median IoU 0.839: the same as `reverse=True` |
| MF, clicks on frames 0 and 20, same cell | both anchors kept (2 masks returned after the second click); 1 of 2 cells correct on every frame, the other 0.89 |
| cost | click pass, 11 cells, 92 frames: 18.8 s, peak 10.7 GiB. Text mode on the window: 11.1 s, peak 34.5 GiB. One tracker state per clicked cell, so time grows with the number of cells; the text-path GPU estimate is an upper bound |

The overlays of frame 0 (red: click masks, green: ST edges) were inspected: the masks sit on
the clicked nuclei.

Changes to the design from Step 0: the empty cache entries (Part 1, segment step 1). The
reversed frame list is confirmed. The docs say that a clicked cell's track ends when the cell
divides.
