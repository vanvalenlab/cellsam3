#!/usr/bin/env python
"""
Download the CellSAM3 flagship weights.

    python scripts/download_model.py                 # -> ./cellsam3_flagship.pt
    python scripts/download_model.py -o /models/w.pt

The download URL is not yet finalized. Set CELLSAM3_WEIGHTS_URL, or edit
WEIGHTS_URL below once the weights are hosted (HuggingFace Hub / S3 / GCS).
"""

import argparse
import os
import sys
from pathlib import Path
from urllib.request import urlopen

# TODO(weights-host): set once the flagship weights are uploaded. Pick one:
#   HuggingFace:  https://huggingface.co/vanvalenlab/cellsam3/resolve/main/cellsam3_flagship.pt
#   S3 (public):  https://<bucket>.s3.amazonaws.com/cellsam3/cellsam3_flagship.pt
#   GCS (public): https://storage.googleapis.com/<bucket>/cellsam3/cellsam3_flagship.pt
WEIGHTS_URL = os.environ.get("CELLSAM3_WEIGHTS_URL", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-o", "--output", default="cellsam3_flagship.pt")
    ap.add_argument("--url", default=WEIGHTS_URL)
    args = ap.parse_args()

    if not args.url:
        sys.exit(
            "No weights URL configured. Set CELLSAM3_WEIGHTS_URL or pass --url. "
            "(The public download location is still TBD — see the TODO in this file.)"
        )

    out = Path(args.output)
    print(f"downloading {args.url} -> {out}", file=sys.stderr)
    with urlopen(args.url) as resp, open(out, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        got = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r  {got / 1e6:.0f} / {total / 1e6:.0f} MB", end="", file=sys.stderr)
    print(f"\nsaved {out} ({out.stat().st_size / 1e6:.0f} MB)", file=sys.stderr)


if __name__ == "__main__":
    main()
