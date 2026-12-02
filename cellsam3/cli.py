r"""Command-line entry point for CellSAM3 inference.

    cellsam3 segment IMAGE.tif [--checkpoint image] [--diameter auto|30] [-o OUT.npy|OUT.tif]
    cellsam3 track SEQ_DIR RES_DIR [--weights video] [--lineage-ckpt lineage] \
        [--dataset NAME] [--no-objects] [--df-no-det] [--points FILE.csv] [--detect]
    cellsam3 track-movie MOVIE.tif OUT_DIR [--weights video] [--lineage-ckpt lineage] \
        [--channel 0] [--diameter auto|F] [--prompt wholecell|nuclear] [--overlay] \
        [--points FILE.csv] [--detect]
    cellsam3 manifest

`segment` reads an image-format checkpoint (`cellsam3.pt`, default) or an assembled video
checkpoint (`cellsam3_video.pt` / `ckpt_l140_graft_Ffinal.pt`, using its detector). `track`
reads a CTC folder of `t*.tif` frames; `track-movie` reads one TIFF or `.npy` movie and writes
`OUT_DIR/RES` (CTC), `OUT_DIR/labels.tif`, `OUT_DIR/report.json` and, with `--overlay`, an
overlay movie. Both tracking commands run the four stages of the v6 system: tracking, objects
(detection fusion), the P5 lineage (with `--lineage-ckpt` or an embedded bundle) and the
hybrid output (see `cellsam3.video.track_video`).

Before numpy and torch load, this module sets `MKL_CBWR=AVX2,STRICT` and `DNNL_MAX_CPU_ISA=AVX2`
unless they are set: the CPU settings that the reference lineage step runs with, so that the
CPU lineage step gives the same numbers on different CPUs. The thread counts are not set (that
would slow the tracking); the lineage model runs on one torch thread (`P4_BUNDLE_THREADS`,
default 1), and on one BLAS thread when `threadpoolctl` is installed.

Checkpoint names, sizes and checksums are listed in `deploy_manifest.json`; remote aliases and
`hf://` URIs are resolved and cached automatically via `cellsam3.resolve_weights`.
"""

from __future__ import annotations

import os
import platform

if platform.machine() in ("x86_64", "AMD64"):
    # before numpy / torch initialise MKL and oneDNN (see the module docstring)
    os.environ.setdefault("MKL_CBWR", "AVX2,STRICT")
    os.environ.setdefault("DNNL_MAX_CPU_ISA", "AVX2")

import argparse
import json
import sys
from importlib import resources
from pathlib import Path

MANIFEST = resources.files("cellsam3") / "deploy_manifest.json"


def _segment_diameter_arg(text: str) -> float | str:
    """`segment --diameter` value: positive pixels or `'auto'`."""
    if text.strip().lower() == "auto":
        return "auto"
    try:
        val = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a positive number of pixels or 'auto', got {text!r}"
        ) from None
    if val <= 0:
        raise argparse.ArgumentTypeError(
            f"diameter must be > 0 (or 'auto'), got {val!r}"
        )
    return val


def _read_image(path: str):
    import numpy as np

    if path.endswith(".npy"):
        return np.load(path)
    from skimage.io import imread

    try:
        return imread(path)
    except ValueError as e:
        if "imagecodecs" not in str(e):
            raise
        from PIL import Image, ImageSequence

        with Image.open(path) as im:
            if getattr(im, "n_frames", 1) > 1:
                return np.stack(
                    [np.asarray(page).copy() for page in ImageSequence.Iterator(im)]
                )
            return np.asarray(im)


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
    out = (
        Path(args.output)
        if args.output
        else image.with_name(f"{image.stem}_labels.npy")
    )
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


def _track_movie(argv: list[str]) -> int:
    from cellsam3.video.run import main_movie

    return main_movie(argv, prog="cellsam3 track-movie")


def _positional_io(rest: list[str]) -> list[str]:
    """`IN OUT ...` -> `--input IN --output OUT ...`, the form the tracking parsers take."""
    if len(rest) >= 2 and not rest[0].startswith("-") and not rest[1].startswith("-"):
        return ["--input", rest[0], "--output", rest[1], *rest[2:]]
    return rest


def _manifest(_: argparse.Namespace) -> int:
    print(json.dumps(json.loads(MANIFEST.read_text()), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "track":
        return _track(_positional_io(argv[1:]))
    if argv and argv[0] == "track-movie":
        return _track_movie(_positional_io(argv[1:]))

    ap = argparse.ArgumentParser(
        prog="cellsam3",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("segment", help="segment one image (tiled when large)")
    s.add_argument("image")
    s.add_argument(
        "--checkpoint",
        default="image",
        help="checkpoint path, hf:// URI, or alias ('image' default, 'video')",
    )
    s.add_argument(
        "--diameter",
        type=_segment_diameter_arg,
        default=None,
        help="cell diameter in pixels, or 'auto' to estimate from the image",
    )
    s.add_argument("--prompt", default="wholecell", choices=["wholecell", "nuclear"])
    s.add_argument("--device", default="cuda")
    s.add_argument("-o", "--output", default=None)
    s.set_defaults(fn=_segment)
    sub.add_parser(
        "track", help="track a CTC-format sequence (see cellsam3 track --help)"
    )
    sub.add_parser(
        "track-movie",
        help="track a TIFF or .npy movie (see cellsam3 track-movie --help)",
    )
    m = sub.add_parser("manifest", help="print the pinned model manifest")
    m.set_defaults(fn=_manifest)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
