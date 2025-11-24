# SAM3 Video Capabilities for Cell Tracking

## Overview

SAM3 has built-in **video object segmentation and tracking** capabilities that could be very useful for cell tracking in time-lapse microscopy videos.

## How SAM3 Video Works

### Architecture
- **Detector**: Finds objects using text/visual/geometric prompts
- **Tracker**: Propagates masks across frames (inherits SAM2 architecture)
- **Shared vision encoder**: 848M parameters total

### Key Capabilities

**1. Text-based Prompting**
```python
# Segment all cells in a video with one prompt
predictor.add_prompt(
    session_id=session_id,
    frame_index=0,  # Prompt on first frame
    text="cell"     # Finds ALL cells automatically
)
```

**2. Automatic Instance Association**
- Detects multiple instances automatically
- Assigns unique object IDs
- Tracks each cell across frames

**3. Temporal Propagation**
```python
# Propagate from frame 0 to end of video
for response in predictor.handle_stream_request(
    request=dict(
        type="propagate_in_video",
        session_id=session_id,
    )
):
    masks_per_frame[response["frame_index"]] = response["outputs"]
```

**4. Interactive Refinement**
- Add/remove objects with point clicks
- Refine segmentation masks
- Remove spurious detections

## Video Data Format

### For Inference

SAM3 accepts two video formats:

**Option 1: JPEG Frame Sequence**
```
video_folder/
├── 00000.jpg
├── 00001.jpg
├── 00002.jpg
...
└── 00100.jpg
```

**Option 2: MP4 Video File**
```
video.mp4
```

Extract frames using ffmpeg:
```bash
ffmpeg -i video.mp4 -q:v 2 -start_number 0 output_dir/'%05d.jpg'
```

### For Training

SAM3's training uses `VideoGroundingDataset` which expects:

**Data structure**: Same as image dataset but with temporal annotations
```python
from sam3.train.data.sam3_video_dataset import VideoGroundingDataset

# Video annotations in COCO format with "track_id" per object
{
  "videos": [...],
  "images": [  # Frames
    {"id": 1, "video_id": 1, "frame_index": 0, ...},
    {"id": 2, "video_id": 1, "frame_index": 1, ...},
  ],
  "annotations": [  # Instance masks per frame
    {
      "id": 1,
      "image_id": 1,
      "track_id": 1,  # Object ID across frames
      "category_id": 1,
      "bbox": [...],
      "segmentation": {...}
    },
    {
      "id": 2,
      "image_id": 2,
      "track_id": 1,  # Same object, next frame
      ...
    }
  ]
}
```

### Key Training Features

**Frame Sampling** (from VideoGroundingDataset):
```yaml
num_stages_sample: 4       # Sample 4 frames per video during training
stage_stride_min: 1        # Minimum spacing between frames
stage_stride_max: 5        # Maximum spacing between frames
random_reverse_time_axis: true  # Randomly reverse video direction
```

**Why frame sampling?**
- Full videos are too long for GPU memory
- Training samples sparse frames (e.g., frames 0, 5, 10, 15)
- Inference uses all frames with stride=1

**Max constraints**:
```yaml
max_ann_per_img: 50              # Max cells per frame
max_masklet_num_in_video: 300    # Max total object instances in video
max_query_num: 81                # Max queries (for training)
```

## Cell Tracking Use Cases

### 1. **Time-Lapse Cell Tracking** (Primary Use Case)

**Scenario**: Track dividing cells over hours

**Workflow**:
```python
# 1. Start session on time-lapse video
response = predictor.start_session(resource_path="timelapse.mp4")

# 2. Add text prompt on first frame
predictor.add_prompt(
    session_id=session_id,
    frame_index=0,
    text="cell"  # Or "nucleus" or "wholecell"
)

# 3. Propagate through all frames
outputs = propagate_in_video(predictor, session_id)

# 4. Extract cell tracks
tracks = {}
for frame_idx, frame_output in outputs.items():
    for obj_id, mask in frame_output.items():
        if obj_id not in tracks:
            tracks[obj_id] = []
        tracks[obj_id].append({
            'frame': frame_idx,
            'mask': mask,
            'bbox': extract_bbox(mask)
        })

# Now you have: tracks[obj_id] = list of masks over time
```

**Benefits**:
- ✅ Automatic cell ID assignment
- ✅ Handles cell division (creates new IDs)
- ✅ Handles cells entering/leaving field of view
- ✅ Temporal consistency (smoother than frame-by-frame)

### 2. **Cell Division Detection**

**Scenario**: Detect when cells divide

```python
# After getting tracks, detect divisions
for obj_id, track in tracks.items():
    areas = [compute_area(t['mask']) for t in track]

    # Check for sudden area increase (possible division)
    for i in range(1, len(areas)):
        if areas[i] > 1.5 * areas[i-1]:
            print(f"Cell {obj_id} may have divided at frame {i}")
```

### 3. **Cell Migration Analysis**

**Scenario**: Track cell movement

```python
# Extract cell centroids over time
for obj_id, track in tracks.items():
    centroids = [compute_centroid(t['mask']) for t in track]

    # Compute velocity
    velocities = []
    for i in range(1, len(centroids)):
        dx = centroids[i][0] - centroids[i-1][0]
        dy = centroids[i][1] - centroids[i-1][1]
        velocity = np.sqrt(dx**2 + dy**2)
        velocities.append(velocity)

    print(f"Cell {obj_id} average speed: {np.mean(velocities):.2f} pixels/frame")
```

### 4. **Interactive Correction**

**Scenario**: Fix tracking errors

```python
# If tracker loses a cell at frame 50
predictor.add_prompt(
    session_id=session_id,
    frame_index=50,
    points=[[x, y]],      # Click on lost cell
    point_labels=[1],     # Positive click
    obj_id=obj_id         # Assign to existing track
)

# Re-propagate from frame 50 onwards
outputs = propagate_in_video(predictor, session_id, start_frame=50)
```

## Training on Video Data

### Adapting Your Cell Videos for SAM3 Training

**Challenge**: Your cell videos are likely NOT in COCO JSON format with track IDs

**Option 1: Convert to COCO-style JSON** (Complex)
```python
# For each video:
# 1. Run cell segmentation frame-by-frame
# 2. Link instances across frames (tracking)
# 3. Assign track_ids
# 4. Convert to COCO JSON format

# This is non-trivial and requires a separate tracker
```

**Option 2: Use Image-Only Training First** (Recommended)
```python
# 1. Train on static images first (Phase 1-4 of implementation plan)
# 2. Test on video inference (no training needed!)
# 3. Optionally: Fine-tune on video later if needed

# SAM3's video tracker is pre-trained from SAM2
# It should work on cells out-of-the-box after image training
```

**Option 3: Extract Frames, Train as Images**
```python
# Extract every Nth frame from videos
# Treat as independent images
# Lose temporal information but simpler

ffmpeg -i video.mp4 -vf "select=not(mod(n\,10))" -vsync 0 frames/frame_%04d.jpg
```

### Video-Specific Dataset Class

If you want to train on video data properly:

```python
class CellVideoDataset(VideoGroundingDataset):
    """
    Loads cell tracking videos with track IDs.

    Requires:
    - Frame-level masks
    - Track IDs linking same cell across frames
    """

    def __init__(self, video_dir, annotations_json, **kwargs):
        # annotations_json should have:
        # - "videos": list of videos
        # - "images": list of frames
        # - "annotations": masks with track_id

        super().__init__(
            img_folder=video_dir,
            ann_file=annotations_json,
            num_stages_sample=4,      # Sample 4 frames per video
            stage_stride_min=1,
            stage_stride_max=5,
            random_reverse_time_axis=True,
            **kwargs
        )
```

**Config for video training**:
```yaml
data:
  train:
    _target_: cellsam3.data.CellVideoDataset
    video_dir: /data1/cellsam/videos
    annotations_json: /data1/cellsam/video_annotations.json
    num_stages_sample: 4
    stage_stride_max: 5
    max_masklet_num_in_video: 300
```

## Recommendations for Your Use Case

### **Phase 1: Start with Image Training** ✅

**Reasons**:
1. Your compiled dataset is images (easier to start)
2. SAM3 video tracker is pre-trained (no video training needed for inference)
3. Can test video inference after image training
4. Video training adds complexity

**Workflow**:
```
1. Train on static images (IMPLEMENTATION_PLAN.md)
2. Load trained model
3. Test on video inference (zero-shot tracking)
4. If tracking quality is good → DONE!
5. If tracking needs improvement → Fine-tune on video
```

### **Phase 2: Test Video Inference** ✅

After image training:

```python
# Load your image-trained model
model = build_sam3_image_model(checkpoint='path/to/trained_cellsam3.pth')
predictor = build_sam3_video_predictor(model=model)

# Test on cell tracking video
response = predictor.start_session(resource_path="cell_timelapse.mp4")
predictor.add_prompt(session_id=session_id, frame_index=0, text="cell")
outputs = propagate_in_video(predictor, session_id)

# Evaluate tracking quality
# - Are cells tracked consistently?
# - Are divisions handled well?
# - Are IDs preserved across frames?
```

### **Phase 3: Video Fine-Tuning (Optional)** 🔄

Only if Phase 2 tracking is insufficient:

**Requirements**:
1. Convert videos to COCO JSON with track IDs
2. Create `CellVideoDataset` class
3. Configure video training params
4. Fine-tune on videos

**Effort**: 2-3 weeks additional work

**Likely outcome**: Probably not needed! SAM3's pre-trained video tracker should work well after image training.

## Quick Test: Video Inference (No Training)

Before committing to video training, test SAM3's video capabilities:

```python
# test_video_inference.py

from sam3.model_builder import build_sam3_video_predictor
import glob

# 1. Load pre-trained SAM3 (no cell-specific training)
predictor = build_sam3_video_predictor()

# 2. Extract frames from your cell video
# ffmpeg -i cell_video.mp4 -q:v 2 frames/'%05d.jpg'

# 3. Run tracking
response = predictor.start_session(resource_path="frames/")
response = predictor.add_prompt(
    session_id=response["session_id"],
    frame_index=0,
    text="cell"
)

# 4. Propagate
outputs = {}
for resp in predictor.handle_stream_request(
    request=dict(type="propagate_in_video", session_id=response["session_id"])
):
    outputs[resp["frame_index"]] = resp["outputs"]

# 5. Visualize
print(f"Tracked {len(outputs)} frames")
print(f"Object IDs: {set(outputs[0].keys())}")
```

**If this works reasonably well → You don't need video training!**

## Summary

### Video Capabilities:
✅ Text-based detection ("cell", "nucleus")
✅ Multi-instance tracking (automatic ID assignment)
✅ Temporal propagation (efficient)
✅ Interactive refinement (fix errors)
✅ Handles cell division, migration, entry/exit

### For Your Implementation:
1. **Start**: Train on images (simpler, faster)
2. **Test**: Video inference after image training
3. **Optionally**: Fine-tune on videos if needed (likely not)

### Video Data Formats:
- **Inference**: JPEG folders or MP4 (easy)
- **Training**: COCO JSON with track_id (complex)

**Bottom line**: SAM3's video capabilities are powerful for cell tracking, but you can likely use them WITHOUT video-specific training after completing image training.
