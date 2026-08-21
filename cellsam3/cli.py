"""Command-line interface.

    cellsam3 info                            # environment + weight cache check
    cellsam3 download                        # pre-fetch weights into the cache
    cellsam3 segment img.tif -o labels.tif   # headless single image or stack
    cellsam3 napari                          # launch the viewer with the widget docked
    cellsam3 serve                           # inference server for a remote napari client

``download`` exists so the ~5 GB fetch happens once, deliberately, at a moment you chose --
rather than inside a napari callback where it looks like the GUI has hung.
"""

from __future__ import annotations

import argparse
import logging
import sys


def _add_common(parser):
    """Add the two options every model-loading subcommand needs.

    ``info`` and ``napari`` do not take them: ``info`` reports the default device rather than
    selecting one, and the napari widget picks its own inside the GUI.
    """
    parser.add_argument(
        "-w", "--weights", default=None,
        help="Local path, hf://owner/repo/file.pt, https:// URL, or a registry name. "
             "Defaults to $CELLSAM3_WEIGHTS then the default release model.",
    )
    parser.add_argument("-d", "--device", default=None,
                        help="cuda | mps | cpu. Default: the best one available.")


def main(argv=None):
    """Parse ``argv`` and dispatch to the selected ``cmd_*`` handler.

    Returns the handler's exit code, or 1 with the help text when no subcommand was given --
    argparse does not treat a missing subcommand as an error, so it is checked explicitly.
    """
    parser = argparse.ArgumentParser(prog="cellsam3", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command")

    p_info = sub.add_parser("info", help="Show device, cache location and known models.")
    p_info.set_defaults(func=cmd_info)

    p_dl = sub.add_parser("download", help="Download weights into the local cache.")
    _add_common(p_dl)
    p_dl.set_defaults(func=cmd_download)

    p_seg = sub.add_parser("segment", help="Segment an image or stack, headless.")
    p_seg.add_argument("input", help="Image file (tif/png/jpg). 2D, or a (T,H,W) stack.")
    p_seg.add_argument("-o", "--output", default=None,
                       help="Output label file. Default: <input>_labels.tif")
    p_seg.add_argument("-p", "--prompt", default="wholecell", choices=["wholecell", "nuclear"])
    p_seg.add_argument("--cell-diameter", type=float, default=None,
                       help="Approx. mean cell diameter in px. Strongly recommended.")
    p_seg.add_argument("--score-threshold", type=float, default=0.6)
    p_seg.add_argument("--no-preprocess", action="store_true",
                       help="Skip training-matched normalisation. Rarely correct.")
    p_seg.add_argument("--no-clahe", action="store_true")
    _add_common(p_seg)
    p_seg.set_defaults(func=cmd_segment)

    p_nap = sub.add_parser("napari", help="Launch the napari viewer with the widget.")
    p_nap.add_argument("image", nargs="?", default=None, help="Optional image to open.")
    p_nap.set_defaults(func=cmd_napari)

    p_srv = sub.add_parser(
        "serve", help="Run the inference server; napari connects to it from a laptop.")
    p_srv.add_argument("--host", default="127.0.0.1",
                       help="Bind address. Default 127.0.0.1 -- reach it over an SSH tunnel.")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--allow-remote", action="store_true",
                       help="Permit a non-loopback bind. No auth exists; firewall it yourself.")
    p_srv.add_argument("--no-load", action="store_true",
                       help="Disable POST /load, so clients cannot swap the checkpoint.")
    _add_common(p_srv)
    p_srv.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return args.func(args) or 0


def cmd_serve(args):
    """Run the inference server (``cellsam3 serve``).

    Binds loopback by default; ``--allow-remote`` is required for any other address because the
    server has no authentication of any kind. Preloading ``--weights`` moves the multi-GB read
    off the first request, which otherwise looks like a hung client.
    """
    from cellsam3.server import run_server

    device = _resolve_device(args.device)
    print(f"cellsam3 serve on http://{args.host}:{args.port}  (device={device})", file=sys.stderr)
    if args.weights:
        print("preloading weights; the first request will not pay for it", file=sys.stderr)
    else:
        print("no --weights given: POST /load before segmenting", file=sys.stderr)
    run_server(host=args.host, port=args.port, weights=args.weights, device=device,
               allow_remote=args.allow_remote, allow_load=not args.no_load)


def _resolve_device(requested):
    """Resolve the device string, importing ``_device`` lazily.

    DO NOT hoist this import to module scope. ``_device`` pulls in torch, and a client-only
    install (the ``napari`` extra without ``local``) has no torch -- ``cellsam3 info`` and
    ``cellsam3 --help`` must still work there, and they are what a user runs to find that out.
    """
    from cellsam3._device import resolve_device

    return resolve_device(requested)


def cmd_info(args):
    """Report the environment (``cellsam3 info``): versions, device, cache, known models.

    This is the triage command. It answers "what will actually run?" rather than "is CUDA
    available?", and it applies the same CUDA-only-kernel shim the loader uses, so a missing
    triton shows up as ``sam3 installed (shimmed)`` instead of a bare ImportError.
    """
    from cellsam3 import __version__, list_models
    from cellsam3._device import is_mps_available, resolve_device
    from cellsam3._weights import _cache_dir

    print(f"cellsam3          {__version__}")

    try:
        import torch

        print(f"torch             {torch.__version__}")
        print(f"cuda available    {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                print(f"  [{i}] {props.name}  {props.total_memory / 1e9:.0f} GB")
        print(f"mps available     {is_mps_available()}")
        # The one line that answers "what will actually run?", which is not the same question
        # as "is CUDA available" on a laptop with neither.
        print(f"device (default)  {resolve_device()}")
    except ImportError:
        print("torch             NOT INSTALLED  (only the remote-server client works)")

    try:
        # Same shim the loader applies, so `info` reports what `segment` will actually get
        # rather than a triton ImportError disguised as "NOT INSTALLED".
        from cellsam3._device import shim_cuda_only_kernels

        shimmed = shim_cuda_only_kernels()
        import sam3  # noqa: F401

        note = "  (CUDA-only kernels shimmed: no triton on this platform)" if shimmed else ""
        print(f"sam3              installed{note}")
    except ImportError as e:
        print("sam3              NOT INSTALLED  (pip install 'sam3 @ git+https://"
              "github.com/facebookresearch/sam3.git')")
        print(f"                  underlying error: {e}")

    cache = _cache_dir()
    print(f"weight cache      {cache}")
    if cache.exists():
        for f in sorted(cache.glob("*.pt")):
            print(f"  {f.name}  {f.stat().st_size / 1e9:.1f} GB")
    else:
        print("  (empty)")

    print("known models:")
    for name, desc in list_models().items():
        print(f"  {name:12s} {desc}")


def cmd_download(args):
    """Pre-fetch weights into the local cache (``cellsam3 download``).

    Exists so the ~5 GB fetch happens once, deliberately, instead of inside a napari callback
    where a silent multi-minute download is indistinguishable from a frozen GUI.
    """
    from cellsam3 import resolve_weights

    path = resolve_weights(args.weights)
    print(f"weights ready: {path}")


def cmd_segment(args):
    """Segment one image or stack headlessly (``cellsam3 segment``) and write a label TIFF.

    Chooses tiled inference from the POST-rescale size: ``--cell-diameter`` zooms the frame, and
    a small image zoomed up can exceed one 1008 px tile. Deciding on the pre-zoom size would
    squash it back down and discard the rescale the user asked for.

    A 3-D input is read as a (T,H,W) stack unless its last axis is <= 4, in which case it is
    treated as channels of a single 2-D image.
    """
    from pathlib import Path

    import numpy as np
    from skimage.io import imread
    import tifffile

    from cellsam3 import get_model, segment, segment_large

    device = _resolve_device(args.device)
    image = imread(args.input)
    print(f"loaded {args.input}  shape={image.shape}  dtype={image.dtype}", file=sys.stderr)

    model = get_model(weights=args.weights, device=device)

    kwargs = dict(
        text_prompt=args.prompt,
        cell_diameter=args.cell_diameter,
        score_threshold=args.score_threshold,
        preprocess=not args.no_preprocess,
        apply_clahe=not args.no_clahe,
    )

    def run(frame):
        # Route on the post-rescale size: a diameter zoom can push a sub-tile image past one
        # tile, and squashing it back down would discard the very rescale that was requested.
        zoom = (80.0 / args.cell_diameter) if args.cell_diameter else 1.0
        if max(frame.shape[0] * zoom, frame.shape[1] * zoom) > 1008:
            return segment_large(model, frame, **kwargs)
        return segment(model, frame, **kwargs)

    # A 3-D array is a stack unless its last axis is small enough to be channels.
    is_stack = image.ndim == 3 and image.shape[-1] > 4
    if is_stack or image.ndim == 4:
        labels = np.stack([run(f) for f in image])
        print(f"segmented {labels.shape[0]} frames", file=sys.stderr)
    else:
        labels = run(image)
        print(f"found {labels.max()} cells", file=sys.stderr)

    out = args.output or str(Path(args.input).with_suffix("")) + "_labels.tif"
    tifffile.imwrite(out, labels.astype(np.int32))
    print(out)


def cmd_napari(args):
    """Launch napari with the CellSAM3 widget docked (``cellsam3 napari``)."""
    import napari

    from cellsam3.napari_plugin import CellSAM3Widget

    viewer = napari.Viewer()
    if args.image:
        viewer.open(args.image)
    viewer.window.add_dock_widget(CellSAM3Widget(viewer), name="CellSAM3", area="right")
    napari.run()


if __name__ == "__main__":
    sys.exit(main())
