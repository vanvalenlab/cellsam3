"""napari widget for CellSAM3.

Drag an image or a video into napari, pick a prompt, hit Segment. Results land in a
Labels layer next to the source.

Two ways to prompt, answering different questions:

  * TEXT ("wholecell" / "nuclear") -- "find every cell". This is the path the flagship
    numbers were measured on, and what you tune is the prompt, the cell diameter and the
    detection thresholds.
  * CLICKS AND BOXES -- "this one, here". Uses SAM 3's interactive branch, which the
    CellSAM3 checkpoint carries fine-tuned. The image is embedded once and each prompt is
    answered against that embedding in single-digit milliseconds, so it is meant to be used
    live rather than as a batch run.

Three things this widget is careful about, because each is a silent-wrong-answer trap:

  * CHANNEL PLACEMENT. The model reads a fixed 3-channel layout,
    ``[0]=empty, [1]=nuclear, [2]=whole-cell``. Handing it a raw RGB micrograph puts the
    nuclear stain wherever the file happened to store it. The channel selectors below
    build the layout explicitly; leave them on "None" only for single-channel images,
    where ``_to_three_channel`` does the right thing on its own.
  * SCALE. Cell diameter is the single largest accuracy factor in this model. The default
    (native, no rescale) is right only when cells are already near ~80 px.
  * TILING. Anything past 1008 px must be tiled rather than squashed to fit, or the
    rescale is thrown away. Handled automatically -- see ``_run_one``.
"""

# NO `from __future__ import annotations` HERE. napari decides whether to hand this widget the
# viewer by looking at `inspect.signature(CellSAM3Widget.__init__)` and matching the raw
# annotation against the Viewer class or one of a few exact strings
# (napari/_qt/_qplugins/_qnpe2.py:_get_widget_viewer_param). Under PEP 563 the annotation
# becomes the string "napari.Viewer", which is on neither list, so napari injects nothing and
# opening the plugin from the Plugins menu dies with
#   TypeError: CellSAM3Widget.__init__() missing 1 required positional argument: 'viewer'
# Evaluating annotations eagerly makes it the real class, which matches regardless of how
# napari spells the string. `cellsam3 napari` hides the bug, because it passes viewer itself.

import logging
from typing import Optional

import numpy as np

import napari
from napari.layers import Image, Points, Shapes
from napari.qt.threading import thread_worker
from magicgui.widgets import (
    CheckBox,
    ComboBox,
    Container,
    FloatSpinBox,
    Label,
    LineEdit,
    ProgressBar,
    PushButton,
    create_widget,
)

logger = logging.getLogger(__name__)

PROMPTS = ["wholecell", "nuclear"]
MODEL_INPUT = 1008  # keep in sync with cellsam3.model.MODEL_INPUT


class CellSAM3Widget(Container):
    """The docked panel: load a model, pick channels and scale, segment, prompt.

    Five stacked sections, in the order you use them -- **Model** (local or remote), **Input**
    (layer and channel mapping), **Parameters** (prompt, diameter, thresholds), **Segment**
    (batch over frames), **Interactive** (clicks and boxes).

    The widget owns no inference logic. It converts napari state into the arguments
    ``cellsam3.segment`` already takes, and the local/remote split lives behind a single
    ``isinstance`` in ``_run_one`` -- so the frame loop, channel mapping and Cancel behave
    identically whichever side the GPU is on.

    Work runs on a napari ``thread_worker``: the GUI thread must never block on a segmentation,
    or Cancel cannot be clicked and the window greys out.
    """
    def __init__(self, viewer: napari.Viewer):
        """Build the panel and wire the callbacks.

        Long by nature -- it is a linear widget-construction script, and each ``self.append`` places
        one row in the panel in the order it appears here. The tooltips are load-bearing
        documentation: they are where a user learns that empty Weights means "keep what the server
        has", and that the channel selectors, not the file, decide the model's channel layout.

        Ends by subscribing to layer insertion and calling ``_on_image_changed`` once, so the layer
        and channel dropdowns are correct for whatever is already open.
        """
        super().__init__()
        self._viewer = viewer
        self._model = None
        self._device = _pick_device()
        self._channels: list[str] = ["None"]
        self._worker = None
        self._session = None        # cached embedding for interactive prompting
        self._session_key = None

        # --- Model -------------------------------------------------------------------
        self.append(Label(value="<b>Model</b>"))

        # Empty = run in this process, which needs torch, SAM 3 and the checkpoint locally.
        # Filled in = this napari is a thin client; only the segment call crosses the network,
        # so panning, zooming and scrubbing stay at native speed. See docs/server.md.
        self._server_url = LineEdit(
            label="Server",
            value="",
            tooltip=(
                "URL of a `cellsam3 serve` process, e.g. http://localhost:8000\n"
                "Leave empty to run the model in this process.\n"
                "Over SSH:  ssh -L 8000:localhost:8000 you@gpu-box"
            ),
        )
        self.append(self._server_url)

        self._weights_input = LineEdit(
            label="Weights",
            value="",
            tooltip=(
                "Local path, hf://owner/repo/file.pt, or an https:// URL.\n"
                "Leave empty to use $CELLSAM3_WEIGHTS or the default release model.\n"
                "A mid-training checkpoint path works directly -- no conversion needed."
            ),
        )
        self.append(self._weights_input)

        self._device_selector = ComboBox(
            label="Device",
            choices=_available_devices(),
            value=self._device,
        )
        self.append(self._device_selector)

        self._load_btn = PushButton(text="Load model", tooltip="Downloads weights if needed.")
        self._load_btn.clicked.connect(self._on_load_model)
        self.append(self._load_btn)

        self._status = Label(value="No model loaded.")
        self.append(self._status)

        # --- Input -------------------------------------------------------------------
        self.append(Label(value="<b>Input</b>"))

        self._im_layer_widget = create_widget(annotation=Image, label="Image")
        self._im_layer_widget.changed.connect(self._on_image_changed)
        self.append(self._im_layer_widget)

        self._nuclear_channel = ComboBox(
            label="Nuclear channel",
            choices=self._get_channels,
            tooltip="Which channel holds the nuclear stain. 'None' if there isn't one.",
        )
        self._wc_channel = ComboBox(
            label="Whole-cell channel",
            choices=self._get_channels,
            tooltip="Which channel holds the whole-cell/membrane stain.",
        )
        for w in (self._nuclear_channel, self._wc_channel):
            w.visible = False
            self.append(w)

        # --- Parameters --------------------------------------------------------------
        self.append(Label(value="<b>Parameters</b>"))

        self._prompt = ComboBox(label="Prompt", choices=PROMPTS, value="wholecell")
        self.append(self._prompt)

        self._cell_diameter = FloatSpinBox(
            label="Cell diameter (px)",
            value=0.0,
            min=0.0,
            max=2000.0,
            step=1.0,
            tooltip=(
                "Approximate mean cell diameter in the source image. The model was trained "
                "with cells normalised to ~80 px, so setting this correctly is worth far "
                "more than any threshold tweak. 0 = no rescale."
            ),
        )
        self.append(self._cell_diameter)

        self._score_threshold = FloatSpinBox(
            label="Score threshold", value=0.6, min=0.0, max=1.0, step=0.05,
            tooltip="Detection confidence cutoff. 0.6 is the shipped default.",
        )
        self.append(self._score_threshold)

        # Single-tile NMS was removed from segment()/_assemble() on 2026-08-06 (E14.3): a
        # controlled measurement showed it changed mSA by less than noise, expected for a
        # DETR trained with Hungarian matching, which does not emit duplicate detections the
        # way anchor-based detectors do. No single-tile control is exposed here anymore --
        # there is nothing left for it to control.
        self._tiled_nms_iou = FloatSpinBox(
            label="NMS IoU (tiled)", value=1.01, min=0.0, max=1.01, step=0.05,
            tooltip=(
                "Within-tile mask NMS on the tiled path, used for images larger than one "
                "tile. Default 1.01 = OFF, matching segment_large() and the published "
                "benchmark numbers. Across-tile duplicates are handled separately, by "
                "interior-centroid ownership."
            ),
        )
        self.append(self._tiled_nms_iou)

        self._preprocess = CheckBox(
            value=True,
            text="Training-matched preprocessing",
            tooltip=(
                "Per-channel min-max + CLAHE, reproducing the training corpus. Turn this "
                "OFF only if your image is already normalised the same way -- the model "
                "never saw raw microscopy."
            ),
        )
        self.append(self._preprocess)

        self._apply_clahe = CheckBox(
            value=True,
            text="Apply CLAHE",
            tooltip="Turn off for input that is already locally equalised (e.g. TissueNet).",
        )
        self.append(self._apply_clahe)

        # --- Run ---------------------------------------------------------------------
        self.append(Label(value="<b>Run</b>"))

        self._all_frames = CheckBox(
            value=True,
            text="Segment all frames (video)",
            tooltip="Off = segment only the frame currently in view.",
        )
        self._all_frames.visible = False
        self.append(self._all_frames)

        self._segment_btn = PushButton(text="Segment", enabled=False)
        self._segment_btn.clicked.connect(self._on_segment)
        self.append(self._segment_btn)

        self._cancel_btn = PushButton(text="Cancel", enabled=False)
        self._cancel_btn.clicked.connect(self._on_cancel)
        self.append(self._cancel_btn)

        self._progress = ProgressBar(value=0, min=0, max=100, visible=False)
        self.append(self._progress)

        # --- Interactive ---------------------------------------------------------------
        # A different question from the text prompt: not "find every cell" but "this one,
        # here". The image is embedded once and each click is answered against that
        # embedding in single-digit milliseconds, so the layers below are meant to be used
        # live -- add a point, hit Segment prompts, add another.
        self.append(Label(value="<b>Interactive (clicks / boxes)</b>"))

        self._add_prompt_layers_btn = PushButton(
            text="Add prompt layers",
            tooltip="Creates an empty Points layer and a Shapes layer to draw prompts in.",
        )
        self._add_prompt_layers_btn.clicked.connect(self._on_add_prompt_layers)
        self.append(self._add_prompt_layers_btn)

        self._points_layer_widget = create_widget(
            annotation=Optional[Points], label="Points",
            options={"nullable": True,
                     "tooltip": "Each point becomes one cell. Add points with napari's "
                                "point tool, then press Segment prompts."},
        )
        self.append(self._points_layer_widget)

        self._shapes_layer_widget = create_widget(
            annotation=Optional[Shapes], label="Boxes",
            options={"nullable": True,
                     "tooltip": "Each rectangle becomes one cell. Draw with napari's "
                                "rectangle tool."},
        )
        self.append(self._shapes_layer_widget)

        self._prompt_btn = PushButton(text="Segment prompts", enabled=False,
                                      tooltip="Segment from the points and boxes above.")
        self._prompt_btn.clicked.connect(self._on_segment_prompts)
        self.append(self._prompt_btn)

        self._prompt_status = Label(value="")
        self.append(self._prompt_status)

        self._viewer.layers.events.inserted.connect(lambda e: self._on_image_changed())
        self._on_image_changed()

    # -- channel plumbing ---------------------------------------------------------------
    def _get_channels(self, *_):
        # magicgui wants a callable here; returning the list directly does not refresh.
        """Return the current channel choices (a magicgui ``choices`` callable).

        magicgui re-invokes this on ``reset_choices()``; handing it the list directly would freeze
        the options at construction time.
        """
        return self._channels

    def _on_image_changed(self, *_):
        # The layer dropdown does not repopulate itself when layers come and go.
        """Re-sync the layer/channel dropdowns after the layer list or selection changes.

        Also drops the cached interactive embedding: different pixels make it stale, and a stale
        embedding answers clicks about the previous image with no visible sign anything is wrong.
        """
        self._im_layer_widget.reset_choices()

        layer = self._im_layer_widget.value
        if layer is None:
            self._all_frames.visible = False
            for w in (self._nuclear_channel, self._wc_channel):
                w.visible = False
            return

        data = np.asarray(layer.data)
        ndim, c_axis = _describe(data)

        n_ch = data.shape[c_axis] if c_axis is not None else 1
        self._channels = ["None"] + [f"Channel {i}" for i in range(n_ch)]
        for w in (self._nuclear_channel, self._wc_channel):
            previous = w.value
            w.reset_choices()
            # Swapping a 5-channel image for a 2-channel one leaves a stale "Channel 4"
            # selected, and _build_input would then index off the end of the array.
            w.value = previous if previous in self._channels else "None"
            w.visible = c_axis is not None

        self._all_frames.visible = ndim == 3  # (T, H, W[, C])
        self._session = None   # different pixels -> the cached embedding is stale

    # -- model loading ------------------------------------------------------------------
    def _on_load_model(self):
        """Load a model -- in this process, or by attaching to a ``cellsam3 serve``.

        A non-empty Server field takes precedence over local loading. The remote branch probes
        ``/health`` BEFORE ``/load`` and throws the result away: a dead tunnel then reports itself as
        a connection problem, instead of surfacing as a checkpoint failure from ``/load``.
        """
        self._load_btn.enabled = False

        source = self._weights_input.value.strip() or None
        server = self._server_url.value.strip()
        device = self._device_selector.value

        if server:
            self._status.value = f"Connecting to {server}..."

            @thread_worker
            def _load_remote():
                from cellsam3.client import RemoteModel

                remote = RemoteModel(server)
                # Probe first, and discard the result. A failed /health names the tunnel as
                # the problem immediately, where a failed /load would blame the checkpoint for
                # a dead connection. The health reported to the caller is the one taken AFTER
                # loading, which is the one that says which checkpoint is resident.
                remote.health()
                remote.load(source)
                return remote, remote.health()

            worker = _load_remote()
            worker.returned.connect(self._on_remote_loaded)
            worker.errored.connect(self._on_error)
            worker.start()
            return

        self._status.value = "Loading model (first run downloads ~5 GB)..."

        @thread_worker
        def _load():
            from cellsam3 import get_model

            return get_model(weights=source, device=device)

        worker = _load()
        worker.returned.connect(self._on_model_loaded)
        worker.errored.connect(self._on_error)
        worker.start()

    def _on_model_loaded(self, model):
        """Adopt a locally loaded model and report the device it landed on."""
        self._model = model
        self._device = self._device_selector.value
        self._status.value = f"Model loaded on {self._device}."
        self._load_btn.enabled = True
        self._segment_btn.enabled = True
        self._prompt_btn.enabled = True
        self._session = None

    def _on_remote_loaded(self, result):
        """Adopt a ``RemoteModel`` and report which checkpoint the server has resident."""
        remote, health = result
        self._model = remote
        self._device = f"{self._server_url.value.strip()} ({health.get('device', '?')})"
        name = (health.get("weights") or "?").split("/")[-1]
        free = health.get("gpu_mem_free_gb")
        self._status.value = (
            f"Remote model ready: {name}" + (f" — {free} GB VRAM free." if free else ".")
        )
        self._load_btn.enabled = True
        self._segment_btn.enabled = True
        self._prompt_btn.enabled = True
        self._session = None

    def _on_error(self, exc):
        """Surface a worker exception in the status line and re-enable the buttons.

        A napari ``thread_worker`` swallows exceptions otherwise, leaving the panel disabled with no
        message -- indistinguishable from a job that is merely slow.
        """
        logger.exception("CellSAM3 widget error", exc_info=exc)
        self._status.value = f"<font color='red'>Error: {exc}</font>"
        self._load_btn.enabled = True
        self._segment_btn.enabled = self._model is not None
        self._cancel_btn.enabled = False
        self._progress.visible = False

    # -- segmentation -------------------------------------------------------------------
    def _build_input(self, frame: np.ndarray, c_axis: Optional[int]) -> np.ndarray:
        """Frame -> what segment() should see.

        With no channel selection we hand the frame over untouched and let
        ``_to_three_channel`` place it. With a selection we build the
        ``[empty, nuclear, whole-cell]`` layout explicitly, because that mapping is the
        one thing the caller knows and the library cannot guess.
        """
        if c_axis is None:
            return frame

        # Normalise to channels-last so indexing below is uniform.
        hwc = np.moveaxis(frame, c_axis, -1) if c_axis != frame.ndim - 1 else frame

        nuc, wc = self._nuclear_channel.value, self._wc_channel.value
        if nuc == "None" and wc == "None":
            return hwc

        out = np.zeros(hwc.shape[:2] + (3,), dtype=hwc.dtype)
        if nuc != "None":
            out[..., 1] = hwc[..., self._channels.index(nuc) - 1]
        if wc != "None":
            out[..., 2] = hwc[..., self._channels.index(wc) - 1]
        return out

    def _run_one(self, frame: np.ndarray) -> np.ndarray:
        """Segment one prepared frame, local or remote. **The client/server split point.**

        Everything around this method is client-side work on the caller's array; only this call needs
        a GPU. Remote sends both NMS knobs because the server decides whether to tile. Local routes on
        the POST-rescale size, since a diameter zoom can push a small frame past one tile.
        """
        diameter = self._cell_diameter.value or None
        kwargs = dict(
            text_prompt=self._prompt.value,
            cell_diameter=diameter,
            score_threshold=self._score_threshold.value,
            preprocess=self._preprocess.value,
            apply_clahe=self._apply_clahe.value,
        )

        # THE SPLIT POINT. Everything above is client-side work on the caller's array, and
        # everything the widget does around this method -- channel mapping, the frame loop,
        # Cancel -- is unchanged by which branch runs. Only this call needs the GPU.
        from cellsam3.client import RemoteModel

        if isinstance(self._model, RemoteModel):
            # Tiling is the server's call: it is the side that knows MODEL_INPUT and has the
            # model. NOTE: RemoteModel.segment() does not currently accept nms_iou or
            # tiled_nms_iou at all -- this call path is separately broken and untouched by
            # this fix; flagged for the server/client API, not the widget's job to work around.
            return self._model.segment(
                frame,
                tiled_nms_iou=self._tiled_nms_iou.value,
                **kwargs,
            )

        from cellsam3 import segment, segment_large

        # Decide on the size AFTER any diameter rescale, since that is what determines
        # whether the model input would exceed one tile. segment() re-checks this internally
        # too; routing here keeps the tiled path's extra knobs (halo, batch) reachable.
        h, w = frame.shape[:2]
        zoom = (80.0 / diameter) if diameter else 1.0
        if max(h * zoom, w * zoom) > MODEL_INPUT:
            return segment_large(self._model, frame, nms_iou=self._tiled_nms_iou.value, **kwargs)
        return segment(self._model, frame, **kwargs)

    def _on_segment(self):
        """Run the batch path over one frame or the whole stack, on a worker thread.

        Builds the frame list first (resolving the channel axis down one for a per-frame view of a
        (T,H,W,C) stack), then hands it to a generator worker that yields progress per frame so the
        bar moves and Cancel stays live.
        """
        layer = self._im_layer_widget.value
        if layer is None or self._model is None:
            return

        data = np.asarray(layer.data)
        ndim, c_axis = _describe(data)

        if ndim == 2:
            frames = [self._build_input(data, c_axis)]
            stack = False
        else:
            # (T, H, W[, C]) -- channel axis was located in the full array, so shift it down
            # one to address the per-frame view.
            frame_c_axis = None if c_axis is None else c_axis - 1
            if self._all_frames.value:
                frames = [self._build_input(f, frame_c_axis) for f in data]
                stack = True
            else:
                t = int(self._viewer.dims.current_step[0])
                t = max(0, min(t, data.shape[0] - 1))
                frames = [self._build_input(data[t], frame_c_axis)]
                stack = False

        self._segment_btn.enabled = False
        self._cancel_btn.enabled = True
        self._progress.visible = True
        self._progress.value = 0
        self._progress.max = len(frames)
        self._status.value = f"Segmenting {len(frames)} frame(s) on {self._device}..."

        run_one = self._run_one

        @thread_worker
        def _run():
            out = []
            for i, frame in enumerate(frames):
                out.append(run_one(frame))
                yield i + 1
            return np.stack(out) if stack else out[0]

        worker = _run()
        worker.yielded.connect(lambda i: setattr(self._progress, "value", i))
        worker.returned.connect(lambda labels: self._on_result(labels, layer))
        worker.errored.connect(self._on_error)
        worker.start()
        self._worker = worker

    def _on_result(self, labels: np.ndarray, source_layer: Image):
        """Write labels into a Labels layer named after the source, replacing any previous run."""
        name = f"{source_layer.name} [{self._prompt.value}]"
        if name in self._viewer.layers:
            self._viewer.layers[name].data = labels
        else:
            self._viewer.add_labels(labels, name=name)

        n = int(labels.max())
        self._status.value = f"Done — {n} cells" + (
            f" (max per frame across {labels.shape[0]} frames)" if labels.ndim == 3 else ""
        )
        self._segment_btn.enabled = True
        self._cancel_btn.enabled = False
        self._progress.visible = False
        self._worker = None

    # -- interactive prompting ----------------------------------------------------------
    def _on_add_prompt_layers(self):
        """Create the two prompt layers and leave napari in point-adding mode."""
        points = self._viewer.add_points(
            name="CellSAM3 points", ndim=2, size=12, face_color="lime", border_color="black",
        )
        shapes = self._viewer.add_shapes(
            name="CellSAM3 boxes", ndim=2, face_color="transparent",
            edge_color="yellow", edge_width=2,
        )
        self._points_layer_widget.reset_choices()
        self._shapes_layer_widget.reset_choices()
        self._points_layer_widget.value = points
        self._shapes_layer_widget.value = shapes
        points.mode = "add"
        self._viewer.layers.selection = {points}
        self._prompt_status.value = "Click cells, then press Segment prompts."

    def _current_frame(self):
        """The 2-D frame the prompts refer to, plus its (t, channel-axis) context."""
        layer = self._im_layer_widget.value
        if layer is None:
            return None, None
        data = np.asarray(layer.data)
        ndim, c_axis = _describe(data)
        if ndim == 2:
            return self._build_input(data, c_axis), layer
        t = int(self._viewer.dims.current_step[0])
        t = max(0, min(t, data.shape[0] - 1))
        frame_c_axis = None if c_axis is None else c_axis - 1
        return self._build_input(data[t], frame_c_axis), layer

    def _session_for(self, frame: np.ndarray):
        """Reuse the embedding while the frame and preprocessing are unchanged.

        Embedding costs ~1s and a prompt costs ~8ms, so rebuilding it per click would make
        the feature feel like the batch path it is meant to complement.
        """
        key = (frame.shape, float(np.asarray(frame, dtype=np.float64).sum()),
               self._preprocess.value, self._apply_clahe.value, id(self._model))
        if getattr(self, "_session_key", None) == key and self._session is not None:
            return self._session
        from cellsam3.client import RemoteModel

        if isinstance(self._model, RemoteModel):
            session = self._model.interactive(
                frame, preprocess=self._preprocess.value,
                apply_clahe=self._apply_clahe.value)
        else:
            from cellsam3 import InteractiveSession

            session = InteractiveSession(
                self._model, frame, preprocess=self._preprocess.value,
                apply_clahe=self._apply_clahe.value)
        self._session, self._session_key = session, key
        return session

    def _on_segment_prompts(self):
        """Answer the current click/box prompts against the cached embedding."""
        frame, layer = self._current_frame()
        if frame is None or self._model is None:
            return

        points = _points_in_frame(self._points_layer_widget.value,
                                  int(self._viewer.dims.current_step[0]))
        boxes = _boxes_in_frame(self._shapes_layer_widget.value,
                                int(self._viewer.dims.current_step[0]))
        if points is None and boxes is None:
            self._prompt_status.value = (
                "<font color='orange'>No prompts. Add points or draw boxes first.</font>")
            return

        n = (0 if points is None else len(points)) + (0 if boxes is None else len(boxes))
        self._prompt_btn.enabled = False
        self._prompt_status.value = f"Segmenting {n} prompt(s)..."

        session_for = self._session_for

        @thread_worker
        def _run():
            session = session_for(frame)
            return session.predict(points=points, boxes=boxes)

        worker = _run()
        worker.returned.connect(lambda labels: self._on_prompt_result(labels, layer))
        worker.errored.connect(self._on_prompt_error)
        worker.start()
        self._worker = worker

    def _on_prompt_result(self, labels: np.ndarray, source_layer: Image):
        """Show the interactive result and report how many objects the prompts produced."""
        name = f"{source_layer.name} [prompts]"
        if name in self._viewer.layers:
            self._viewer.layers[name].data = labels
        else:
            self._viewer.add_labels(labels, name=name)
        n = len(np.unique(labels)) - (1 if (labels == 0).any() else 0)
        self._prompt_status.value = f"Done — {n} cell(s) from prompts."
        self._prompt_btn.enabled = True
        self._worker = None

    def _on_prompt_error(self, exc):
        """Report an interactive failure and discard the cached embedding.

        A failed embed must not stay cached, or every later click retries against a broken session.
        """
        logger.exception("CellSAM3 interactive error", exc_info=exc)
        self._prompt_status.value = f"<font color='red'>Error: {exc}</font>"
        self._prompt_btn.enabled = True
        self._session = None          # a failed embed must not be cached
        self._worker = None

    def _on_cancel(self):
        """Ask the running worker to stop and restore the buttons.

        ``quit()`` is cooperative: it takes effect at the worker's next yield, i.e. after the frame
        in flight. There is no way to interrupt a single ``segment()`` call mid-flight.
        """
        if self._worker is not None:
            self._worker.quit()
        self._status.value = "Cancelled."
        self._segment_btn.enabled = True
        self._cancel_btn.enabled = False
        self._progress.visible = False


# --- prompt-layer helpers --------------------------------------------------------------
# napari stores coordinates as (row, col) = (y, x); SAM wants (x, y). Getting this backwards
# does not raise -- it silently segments the mirror-image location, which on a dense field of
# cells looks like the model being wrong rather than the caller.
def _points_in_frame(layer, t: int):
    """Points layer -> (N, 2) float array of (x, y), or None."""
    if layer is None or len(layer.data) == 0:
        return None
    data = np.asarray(layer.data, dtype=np.float64)
    if data.shape[1] >= 3:                       # (t, y, x) on a stack: this frame only
        data = data[np.round(data[:, 0]).astype(int) == t][:, -2:]
    if len(data) == 0:
        return None
    return data[:, ::-1].astype(np.float32)      # (y, x) -> (x, y)


def _boxes_in_frame(layer, t: int):
    """Shapes layer -> (N, 4) float array of (x0, y0, x1, y1), or None.

    Any shape is reduced to its bounding box, so a hand-drawn polygon or ellipse works as a
    box prompt rather than being silently ignored.
    """
    if layer is None or len(layer.data) == 0:
        return None
    boxes = []
    for verts in layer.data:
        v = np.asarray(verts, dtype=np.float64)
        if v.shape[1] >= 3:                      # (t, y, x): keep shapes on this frame
            if int(round(v[0, 0])) != t:
                continue
            v = v[:, -2:]
        ys, xs = v[:, 0], v[:, 1]
        boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])
    return np.asarray(boxes, dtype=np.float32) if boxes else None


# --- helpers ---------------------------------------------------------------------------
def _describe(data: np.ndarray):
    """Return ``(spatial_ndim, channel_axis)`` for a napari image array.

    ``spatial_ndim`` is 2 for a single frame and 3 for a time series; ``channel_axis`` is
    the index of the channel axis in ``data``, or None if there isn't one.

    The heuristic: an axis of length <= 4 that is not the leading axis of a 4-D array is a
    channel axis. It is only a heuristic -- a 3-frame movie is indistinguishable from a
    3-channel image by shape alone -- which is exactly why the channel selectors are
    user-facing rather than inferred silently.
    """
    shape = data.shape
    if data.ndim == 2:
        return 2, None
    if data.ndim == 3:
        # (H, W, C) or (T, H, W)
        if shape[-1] <= 4:
            return 2, 2
        return 3, None
    if data.ndim == 4:
        # (T, H, W, C) or (T, C, H, W)
        if shape[-1] <= 4:
            return 3, 3
        if shape[1] <= 4:
            return 3, 1
        return 3, 3
    raise ValueError(f"Unsupported image shape {shape}; expected 2-4 dimensions.")


def _available_devices() -> list[str]:
    """Devices this machine can actually run on, best first.

    Ordering matters: it is what the dropdown defaults to. cuda is inserted last so it lands
    ahead of mps, matching `_device.resolve_device`; a viewer that offered a different default
    from the CLI would be a bug report about "the same image giving different results".
    """
    from cellsam3._device import is_mps_available

    devices = ["cpu"]
    try:
        import torch

        if is_mps_available():
            devices.insert(0, "mps")
        if torch.cuda.is_available():
            devices.insert(0, "cuda")
    except ImportError:
        pass
    return devices


def _pick_device() -> str:
    """The device to preselect in the dropdown: the best one available."""
    from cellsam3._device import resolve_device

    return resolve_device()
