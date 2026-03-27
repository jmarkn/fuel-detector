# FRC Ball Counter

A real-time ball counting system for FRC rebuilt fuel coming out of hub. Mostly built with gemini 3.1 pro.

## Prerequisites

- [uv](https://github.com/astral-sh/uv) (recommended)
- Python 3.11+
- USB Camera (portrait orientation recommended)

## Installation

```bash
uv sync
```

## Running the Application

To run with a live camera:
```bash
uv run ball-counter --source 0
```

To run against a pre-recorded video:
```bash
uv run ball-counter --source tests/videos/sample.mov
```

### Hotkeys
- `space`: **Pause/Resume** - Toggle playback state.
- `.`: **Step** - Advance a single frame when paused.
- `m`: **Mask View** - Toggle binary mask view to see what the computer "sees".
- `t`: **Tune** - Toggle live HSV sliders while the video is playing.
- `r`: **Re-calibrate** - Enter ROI selection and HSV tuning mode.
- `c`: **Reset** - Set "IN" and "OUT" counts back to zero.
- `d`: **Debug** - Toggle display of ball IDs, motion trails, and raw detections.
- `q`: **Quit** - Close the application.

## Calibration Mode

If `config/zones.json` is missing or if you press `r`, the app enters calibration mode:
1. **IN Zone**: Click and drag to draw a red rectangle at the ball entrance.
2. **OUT Zone**: Click and drag to draw a green rectangle at the ball exit.
3. **HSV Tuning**: Use the sliders in the secondary window to isolate the yellow balls.
4. **Save**: Press **ENTER** to save settings and begin counting.

## Configuration (`config/config.json`)

### Detection

| Parameter | Default | Effect |
|-----------|---------|--------|
| `hsv_yellow_lower` | `[20, 100, 100]` | Lower HSV bound for yellow detection. Tune via GUI sliders (`t`). |
| `hsv_yellow_upper` | `[35, 255, 255]` | Upper HSV bound for yellow detection. |
| `min_ball_area` | `500` | Minimum pixel area for a contour to be considered a ball. |
| `max_ball_area` | `50000` | Maximum pixel area. Prevents large background blobs from being tracked. |
| `min_circularity` | `0.6` | How round a contour must be (0.0–1.0). 1.0 is a perfect circle. |
| `blur_size` | `5` | Gaussian blur kernel size (must be odd). Higher values smooth reflections but may merge nearby balls. |
| `morph_kernel_size` | `2` | Morphological open/close kernel size for noise removal. |
| `dilation_iterations` | `1` | Number of dilation passes. Helps close small holes in the mask. |

### Tracking

| Parameter | Default | Effect |
|-----------|---------|--------|
| `tracker_max_distance` | `80` | Max pixels a ball can move between frames to still be matched to the same ID. |
| `tracker_max_missing_frames` | `10` | How many frames a ball can disappear before its ID is deleted. |
| `trail_length` | `8` | Number of past positions displayed as a motion trail. |

### Counting

| Parameter | Default | Effect |
|-----------|---------|--------|
| `debounce_frames` | `5` | Wait time (in frames) after a count before the same ball ID can be counted again. |
| `min_frames_in_zone` | `3` | Number of consecutive frames a ball must be inside a zone before it counts. |

### Anchor (AprilTag Zone Locking)

These settings control how bounding boxes are anchored to physical structures using AprilTag markers. When enabled, zones follow camera movement (pan/tilt/zoom, handheld shake).

| Parameter | Default | Effect |
|-----------|---------|--------|
| `anchor_enabled` | `true` | Enable/disable AprilTag-based zone anchoring. |
| `aruco_dictionary` | `DICT_APRILTAG_36h11` | ArUco dictionary for marker detection. Standard FRC field markers use 36h11. |
| `anchor_min_markers` | `1` | Minimum number of matched markers required to compute a valid homography. |
| `anchor_grace_frames` | `15` | Frames to keep using last-known zone positions when markers temporarily vanish. |
| `anchor_smooth_window` | `5` | Rolling average window size for zone position smoothing (reduces jitter). |

## Known Issues

- **Recording Replays**: If `--record` is used during a video replay, the recording follows the playback state exactly. If you pause the video, the recording also pauses. If you single-step (`.`), the recording only adds that one frame.
- **Resolution Sensitivity**: Detection parameters like `min_ball_area` and `max_ball_area` are calibrated for a specific resolution (typically 1280x720). If switching between Landscape (1280x720) and Portrait (720x1280) videos, or using higher resolution sources, these areas may need to be re-tuned as the balls will appear larger or smaller in pixels.
- **Overlapping Objects**: Clumped balls (touching each other) are currently detected as a single large blob. The tracker uses velocity prediction to maintain IDs, but counting accuracy may drop if balls never separate while passing through a zone (eg. you have a lot of overlapping balls going through at once).

## Contribution Policy

This repository is public and we **welcome community contributions**! 

If you'd like to improve the project, please fork the repository and submit a Pull Request. All PRs are subject to review before being merged. See [CONTRIBUTING.md](CONTRIBUTING.md) for more details.
