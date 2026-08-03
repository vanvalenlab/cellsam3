# Client/server mode

Run the model on the GPU box, run napari on your laptop.

X11 and VNC both move the *interface* across the network: every pan, zoom, contrast tweak and
frame scrub is a round-trip, which is why they feel laggy over anything but a LAN. But only one
operation in this package actually needs the GPU — the `segment()` call. So the program splits
cleanly at that line: the viewer, the layers and all the interaction stay local and native, and
the network carries one image up and one label map down, once per segmentation.

```
  YOUR LAPTOP                                A6000 BOX (headless)
  ┌───────────────────────────┐              ┌──────────────────────────┐
  │ napari + the widget       │  image  →    │ cellsam3 serve           │
  │ pan / zoom / scrub        │ ───────────▶ │  model resident on GPU   │
  │                           │ ◀─────────── │  segment() / _large()    │
  │ no torch, no SAM 3,       │  ← labels    │  no Qt, no X11           │
  │ no 3.4 GB checkpoint      │              │  loads weights ONCE      │
  └───────────────────────────┘              └──────────────────────────┘
```

The shared-model property matters more than it looks. Two people using the GUI today means two
copies of a 3.4 GB checkpoint in VRAM and two multi-minute loads. One server means one load, and
the second person's first segmentation is instant.

## Setup

Three parts. The first two are one-time; only step 3 is per-session.

Throughout, `gpu-box` means the machine with the GPU. Use its **hostname**, not its IP — SSH
keys are recorded per name, and connecting by IP makes it prompt you to re-verify the host.

### 1. On the GPU box — once

```bash
conda activate cellsam3
pip install -e ".[local,server]"          # `local` = torch etc; `server` = fastapi + uvicorn

tmux new -s cellsam3                      # so it survives you logging out
CUDA_VISIBLE_DEVICES=0 cellsam3 serve \
    --weights ~/.deepcell/models/cellsam3/cellsam3_e64_ep524.pt
```

Wait for `Application startup complete`, then press **Ctrl-B**, release, press **D**. That
detaches tmux and leaves the server running; you can log out. To look at it later:
`tmux attach -t cellsam3`.

**Always pass `--weights`.** It preloads, so the first request doesn't pay the ~20 s load — and
more importantly it is what makes the client's empty Weights field work. The registry default
cannot stand in: those weights are not published yet, so a server started bare has nothing
resident and every client must name a checkpoint path explicitly.

**Pin the GPU with `CUDA_VISIBLE_DEVICES`, never `--device cuda:0`.** Indexed device strings
silently produce a broken model — see [Device selection](#device-selection).

### 2. On your laptop — once

The package must land in **the same Python that runs your napari**. That is the single most
common setup mistake, and it presents as the plugin simply not appearing in the menu.

```bash
conda activate napari-env                 # whichever env has napari
python -m pip install "cellsam3 @ git+https://github.com/vanvalenlab/cellsam3-public.git"
```

That pulls only numpy, scipy and requests. No torch, no SAM 3, no checkpoint, and nothing
version-pinned that could disturb an environment it is dropped into.

If you are not sure which interpreter napari uses, install from inside napari itself —
**Window → console** — which targets the right one by construction:

```python
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install",
                "cellsam3 @ git+https://github.com/vanvalenlab/cellsam3-public.git"])
```

Restart napari afterwards so the plugin registers.

Optional but worth the minute — stop SSH asking for a password on every tunnel:

```bash
ssh-keygen -t ed25519         # only if you don't already have a key; press Enter through it
ssh-copy-id you@gpu-box
```

### 3. Every session

Open the tunnel. `-f -N` backgrounds it, so you get your prompt back and don't need a second
terminal:

```bash
ssh -f -N -L 8000:localhost:8000 you@gpu-box
curl -s localhost:8000/health
```

That `curl` is the one diagnostic worth remembering. If it prints JSON with `"loaded": true`,
both the tunnel and the server are fine and anything that fails next is in napari:

```json
{"status":"ok","loaded":true,"weights":".../cellsam3_e64_ep524.pt",
 "device":"cuda","busy":false,"gpu_name":"NVIDIA RTX A6000","gpu_mem_free_gb":17.6}
```

The memory fields are best-effort and depend on the backend: on CUDA they are the driver's
free/total, and on a server running with `--device mps` they are the headroom below Metal's
recommended maximum (memory there is shared with the rest of the machine, so there is no
"total" to report). They are absent entirely on CPU.

Then start napari and open the widget — either `cellsam3 napari`, which docks it for you, or
plain `napari` and **Plugins → CellSAM3**. Fill in:

| field | value |
|---|---|
| **Server** | `http://localhost:8000` — **`http`, not `https`** |
| **Weights** | leave **empty** to use what the server already has |
| **Device** | ignore; it only applies when running locally |

Press **Load model**. Success looks like:

```
Remote model ready: cellsam3_e64_ep524.pt — 17.6 GB VRAM free
```

Now pick your image and **set Cell diameter** before pressing Segment. It is the approximate
mean cell diameter in pixels, it is the single largest accuracy factor in the model, and
leaving it at 0 is the most common reason a first run looks wrong. Nothing about client/server
mode changes that.

Everything else — channel selectors, thresholds, the frame loop, Cancel — behaves exactly as in
local mode, because all of it operates on the client side of the split.

### Interactive prompting (clicks and boxes)

Under **Interactive** in the widget, press **Add prompt layers**. That creates a Points layer
and a Shapes layer and puts napari in point-adding mode. Click cells — each click becomes one
cell — or draw rectangles, then press **Segment prompts**. Results land in a separate
`… [prompts]` Labels layer, so they don't overwrite a text-prompted run.

Why this is fast: embedding the image costs ~1 s, but answering a prompt against an existing
embedding costs ~10 ms *including the network round trip*. The widget keeps the embedding and
reuses it while the frame and preprocessing settings are unchanged, so add-a-click / re-run is
an interactive loop rather than a batch job. Only coordinates cross the wire after the first
call — a few hundred bytes.

The server keeps the **2** most recent embeddings, because each holds a backbone pyramid worth
a few hundred MB of VRAM on the same card as the model. Prompting against one that has been
evicted returns 409, and the client silently re-embeds and retries — you should never see it.

```python
model = RemoteModel("http://localhost:8000")
s = model.interactive(image)                 # embeds once, server-side
labels = s.predict(points=[(x, y), ...])     # one cell per point
labels = s.predict(boxes=[(x0, y0, x1, y1)])
```

Same API locally, without a server:

```python
from cellsam3 import InteractiveSession, get_model

s = InteractiveSession(get_model(), image)
labels = s.predict(points=[(x, y)])
```

Points default to **one cell per click**, which is not SAM's own convention — there a set of
points describes a single mask. Pass `point_groups` to get that behaviour, which is how a
negative click carves a neighbour out of its group's mask:

```python
s.predict(points=[(x1, y1), (x2, y2)], point_labels=[1, 0], point_groups=[0, 0])
```

Interactive prompting has no tiled path: a prompt names a location in the whole image, and
tiling would have to guess which tile owns it. SAM 3 embeds at 1008×1008 regardless of image
size, so on a very large image the mask detail is bounded by that rather than by the original
pixel grid.

### Without napari

```python
from cellsam3.client import RemoteModel

model = RemoteModel("http://localhost:8000")     # a bare "localhost:8000" also works
model.load("/scratch/experiments/e64/checkpoints/best.pt")   # path on the SERVER
labels = model.segment(image, cell_diameter=40)
```

## Troubleshooting

Each of these is a real error with a specific cause. The literal message is given so it can be
searched for.

| symptom | cause | fix |
|---|---|---|
| `SSLError: [SSL: WRONG_VERSION_NUMBER]` | you typed `https://` | use `http://` — the server has no certificate |
| `bind [127.0.0.1]:8000: Address already in use` | something on **your laptop** holds port 8000 | tunnel a different *local* port: `ssh -f -N -L 8001:localhost:8000 …`, then use `http://localhost:8001`. Find the squatter with `lsof -nP -iTCP:8000 -sTCP:LISTEN` |
| `cannot reach http://localhost:8000` | tunnel is down | re-run the `ssh -f -N` line; confirm with `curl` |
| `CellSAM3` missing from the Plugins menu | installed into a different Python than napari | reinstall from napari's own console (step 2) |
| `TypeError: CellSAM3Widget.__init__() missing 1 required positional argument: 'viewer'` | version older than `5806c4d` | upgrade the client |
| `loading model failed [500]: RepositoryNotFound` | server older than `84ef70a`, **or** started without `--weights` | upgrade the server, or put the checkpoint's server-side path in the Weights field |
| `The authenticity of host … can't be established` | you connected by IP, not hostname | use the hostname |
| status stuck on `Segmenting…` | a long tiled job, or a queued one | `curl -s localhost:8000/health` — `"busy": true` means it is working, not hung |

Upgrading the client, once the tunnel is already correct:

```bash
python -m pip install --force-reinstall --no-deps --no-cache-dir \
  "cellsam3 @ git+https://github.com/vanvalenlab/cellsam3-public.git"
```

`--no-deps` because the dependencies are already right and there is no reason to let pip
re-resolve them.

## Endpoints

| | |
|---|---|
| `GET /health` | liveness, resident checkpoint, device, free VRAM, whether a job is running |
| `GET /models` | registry entries plus checkpoints already in the server's cache |
| `POST /load` | `{"weights": "..."}` — swap the resident checkpoint |
| `POST /segment` | `.npy` image body + params in the query string → `.npy` int32 labels |
| `POST /embed` | `.npy` image → `{"image_id": ...}`, an embedding kept for prompting |
| `POST /prompt` | `.npz` of points/boxes + `image_id` → `.npy` int32 labels |

`/load` is what makes "look at a run in progress" practical: the weights stay next to the GPU
and you just name one, instead of copying 3.4 GB to a laptop per checkpoint.

### Wire format

`.npy`, both directions. It already carries dtype, shape and byte order, round-trips uint16
microscopy and int32 labels exactly, and needs nothing beyond numpy. A 1024×1024 uint16 frame is
~2 MB up and ~4 MB down; a 4k×4k frame is ~32 MB up, a second or two on a LAN and still far less
than the inference it triggers. Both ends use `allow_pickle=False` — these are bytes off a
socket, and pickle would make that arbitrary code execution.

Whether to tile is the **server's** decision, not the client's: it is the side that knows
`MODEL_INPUT` and holds the model, so a client carrying no torch still gets the tiled path.

Because of that, the client sends **both** NMS knobs on every request — it cannot know which
path will be taken. `nms_iou` (default 0.8) applies when the frame fits one tile,
`tiled_nms_iou` (default 1.01 = off) when it does not. These are the same defaults the local
path uses, so a remote call and a local call on the same frame agree exactly.

## Security

The server has **no authentication**, and `/load` reads file paths out of the request. It
therefore binds `127.0.0.1` and refuses anything else unless you pass `--allow-remote`. Reach it
through an SSH tunnel:

```bash
ssh -L 8000:localhost:8000 you@gpu-box
```

That way the only thing listening on the network is sshd, which already handles authentication,
and you never have to think about auth here at all. If you do expose it, put it behind a
firewall you control, and consider `--no-load` to stop clients naming arbitrary paths.

## Concurrency

One model, one CUDA context, one lock. Concurrent requests queue rather than interleave — two
segmentations sharing a GPU would at best contend for VRAM and at worst OOM a job that would
have succeeded alone. Peak measured usage is ~12.4 GB for a 2048×2048 tiled frame, so a single
job fits an A6000 comfortably; two large ones need not.

Run a single worker. `/health` reports `busy` so a client can tell "queued" from "hung".

## Failure modes that don't exist in local mode

- **Server not running / tunnel down** — the client fails fast on connect (5 s) and says so,
  naming the tunnel rather than the checkpoint.
- **Server dies mid-request** — surfaces as a connection error in the widget's status line.
- **Long jobs** — the read deadline is 900 s, generous because a tiled 4k frame legitimately
  takes minutes. On timeout the client tells you the work may still be running and points at
  `/health`. It does *not* hang forever, which is the failure a napari worker thread cannot be
  interrupted out of.
- **CUDA OOM on the server** — returned as `507` with the actual remedy, not a bare 500.

## Device selection

`--device cuda | mps | cpu`, defaulting to the best available. `cellsam3 serve` prints what it
chose, and `/health` reports it.

This used to be a section about a limitation: only the literal string `"cuda"` worked, because
SAM 3 hardcodes CUDA in two constructor-time caches and only honours that exact string when
placing the model. `cellsam3._device` now works around both, so `cpu`, `mps` and `cuda:1` are
real options — see [apple-silicon.md](apple-silicon.md) for what each one costs.

Two things that have not changed:

- **Pick the physical GPU with `CUDA_VISIBLE_DEVICES`, not with `--device cuda:1`.** Both work
  now, but only the environment variable also confines the allocator, which is what you want
  when sharing a box.
- **A CPU-only server is possible but rarely what you want.** Minutes per tile, and it holds
  the lock for all of them.

## What this does not do

- No authentication, no TLS, no multi-user isolation. One lab, one tunnel.
- No batching across clients — requests are serialised.
- No streaming progress for a single frame. The widget's progress bar advances per *frame* in a
  stack, so a long single-frame tiled job shows one step.
