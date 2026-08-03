# Weights: resolution, caching, and the DeepCell migration

Everything goes through `cellsam3._weights.resolve_weights()`, which returns a local `Path`
to a checkpoint, downloading it if needed.

```python
from cellsam3 import resolve_weights

resolve_weights()                                        # $CELLSAM3_WEIGHTS, then default
resolve_weights("/scratch/runs/e64/checkpoints/best.pt") # local, used as-is
resolve_weights("hf://vanvalenlab/cellsam3/flagship.pt")
resolve_weights("https://example.org/flagship.pt")
resolve_weights("flagship")                              # registry name
```

Resolution order: **a path that exists on disk always wins.** That's deliberate — the
mid-training-checkpoint case must never be second-guessed by the registry or by the network.

## Cache

Default `<repo>/weights/` -- beside the code that uses it, so a checkout is self-contained.
Falls back to `~/.deepcell/models/cellsam3/` when the repo directory is not writable (an
installed wheel, a read-only mount), matching cellSAM so a machine with both packages keeps
one models directory. Override with `CELLSAM3_CACHE`.

A cached file whose md5 matches the registry's `asset_hash` is reused without a network
round-trip. When `asset_hash` is `None` — which it is for every entry right now — any existing
file is accepted unverified, because during testing the checkpoint changes faster than anyone
will update a hash. Delete the file to force a re-download.

Downloads go to `<name>.part` and are renamed only on completion, so an interrupted transfer
can't leave a truncated file that the cache would later hand to `torch.load`.

## Testing on HuggingFace

While DeepCell isn't live, HuggingFace is the path of least resistance.

```bash
pip install huggingface_hub
huggingface-cli login                 # or export HF_TOKEN=hf_...

# Export a training checkpoint to weights-only first (~halves the file):
python -c "
import torch, sys
ckpt = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
sd = ckpt.get('model_state_dict', ckpt)
sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
torch.save({'model_state_dict': sd}, sys.argv[2])
" experiments/<run>/checkpoints/best.pt cellsam3_flagship.pt

huggingface-cli upload <you>/cellsam3-testing cellsam3_flagship.pt --private
```

Then either set the environment variable:

```bash
export CELLSAM3_WEIGHTS=hf://<you>/cellsam3-testing/cellsam3_flagship.pt
```

or point the registry's default entry at it without touching code:

```bash
export CELLSAM3_HF_REPO=<you>/cellsam3-testing
export CELLSAM3_HF_FILE=cellsam3_flagship.pt
```

**Keep the repo private until the license lands.** The weights are a fine-tune of Meta's
SAM 3 and its terms flow through — see [NOTICE](../NOTICE).

The export step is optional: `load_model` reads `model_state_dict` and strips `module.`
prefixes itself, so a raw training checkpoint loads fine. Exporting just moves ~4 GB of
optimizer state off the wire.

## Switching to DeepCell

`_fetch_deepcell()` in `_weights.py` is a stub that raises with instructions. To land it:

1. Upload the weights to the DeepCell bucket; note the `s3_key`.
2. In `_MODEL_VERSIONS["flagship"]`, set `asset_key` to that key, `asset_hash` to the file's
   md5, and `backend` to `"deepcell"`.
3. Implement `_fetch_deepcell` — port `cellSAM/_auth.py::fetch_data`, which already does
   exactly this. The flow is: read `DEEPCELL_ACCESS_TOKEN`, `POST {"s3_key": ...}` to
   `https://users.deepcell.org/api/getData/` with an `X-Api-Key` header, take the presigned
   `url` from the response, and hand it to `_fetch_url`.

The registry already carries the `asset_key` / `asset_hash` fields that backend needs, so
nothing above the registry changes — the CLI, the napari widget and `get_model` are all
unaffected. Worth porting cellSAM's error handling too: it turns a missing key into
"Object <key> not found" and an expired token into a message pointing at users.deepcell.org,
rather than a bare HTTP status.
