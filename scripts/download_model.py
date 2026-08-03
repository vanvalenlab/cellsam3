#!/usr/bin/env python
"""
Download the CellSAM3 weights.

    python scripts/download_model.py                        # into the cache
    python scripts/download_model.py -o /models/w.pt        # and copy it here
    python scripts/download_model.py --url https://...      # from a specific URL

THIS IS A THIN WRAPPER around ``cellsam3._weights.resolve_weights`` -- the same code the CLI,
the napari widget and ``get_model`` use. It used to be a standalone urllib downloader, which
meant the repo had two ways to fetch weights that cached in different places, verified
different things, and disagreed about what "the default model" was.

``cellsam3 download`` is the same thing with a shorter name; this file exists for anyone
following older instructions, and for the ``-o`` case.

Sources, in the order they are consulted: ``--url`` / ``--weights``, then
``$CELLSAM3_WEIGHTS_URL``, then ``$CELLSAM3_WEIGHTS``, then the default registry entry.
See docs/weights.md.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", default=None,
                    help="Copy the resolved checkpoint here. Default: leave it in the cache "
                         "and print the path.")
    ap.add_argument("-w", "--weights", "--url", dest="weights", default=None,
                    help="Local path, hf://owner/repo/file.pt, https:// URL, or a registry "
                         "name. Default: $CELLSAM3_WEIGHTS, then the default release model.")
    args = ap.parse_args()

    from cellsam3 import resolve_weights

    # CELLSAM3_WEIGHTS_URL was this script's own variable before weight resolution was shared.
    source = args.weights or os.environ.get("CELLSAM3_WEIGHTS_URL") or None
    path = resolve_weights(source)

    if args.output:
        out = Path(args.output)
        if out.resolve() != Path(path).resolve():
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, out)
        path = out

    print(f"weights ready: {path}  ({Path(path).stat().st_size / 1e9:.1f} GB)", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
