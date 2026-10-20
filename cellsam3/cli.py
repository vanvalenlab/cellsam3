r"""Command-line entry point for CellSAM3 inference.

    cellsam3 segment IMAGE.tif --checkpoint soup_15_34.pt [--diameter 30] [-o OUT.npy|OUT.tif]
    cellsam3 track SEQ_DIR RES_DIR --weights ckpt_final_step03500.pt --backbone-ckpt soup_15_34.pt \
        --tracker-ckpt sam3.1_multiplex.pt [--lineage-ckpt lineage.pt] [--dataset NAME]
    cellsam3 manifest

Checkpoint names, sizes and checksums are listed in `deploy_manifest.json`; weights are not
included in this repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path

MANIFEST = resources.files("cellsam3") / "deploy_manifest.json"


def _read_image(path: str):
    import numpy as np

    if path.endswith(".npy"):
        return np.load(path)
    from skimage.io import imread

    return imread(path)


def _segment(args: argparse.Namespace) -> int:
    import numpy as np

    from cellsam3.model import load_model, segment

    model = load_model(args.checkpoint, device=args.device)
    labels = segment(
        model,
        _read_image(args.image),
        cell_diameter=args.diameter,
        text_prompt=args.prompt,
        device=args.device,
    )
    image = Path(args.image)
    out = Path(args.output) if args.output else image.with_name(f"{image.stem}_labels.npy")
    if out.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        tifffile.imwrite(out, labels.astype(np.int32), compression="zlib")
    else:
        out = out.with_suffix(".npy")
        np.save(out, labels.astype(np.int32))
    print(f"{int(labels.max())} cells -> {out}")
    return 0


def _track(argv: list[str]) -> int:
    from cellsam3.video.run import main

    return main(argv, prog="cellsam3 track")


def _manifest(_: argparse.Namespace) -> int:
    print(json.dumps(json.loads(MANIFEST.read_text()), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "track":
        rest = argv[1:]
        if len(rest) >= 2 and not rest[0].startswith("-") and not rest[1].startswith("-"):
            rest = ["--input", rest[0], "--output", rest[1], *rest[2:]]
        return _track(rest)

    ap = argparse.ArgumentParser(
        prog="cellsam3", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("segment", help="segment one image (tiled when large)")
    s.add_argument("image")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--diameter", type=float, default=None, help="cell diameter in pixels, if known")
    s.add_argument("--prompt", default="wholecell", choices=["wholecell", "nuclear"])
    s.add_argument("--device", default="cuda")
    s.add_argument("-o", "--output", default=None)
    s.set_defaults(fn=_segment)
    sub.add_parser("track", help="track a CTC-format sequence (see cellsam3 track --help)")
    m = sub.add_parser("manifest", help="print the pinned model manifest")
    m.set_defaults(fn=_manifest)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
