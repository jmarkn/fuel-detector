# FRC Ball Counter

A real-time ball counting system for FRC rebuilt fuel coming out of hub.

## Prerequisites

- [uv](https://github.com/astral-sh/uv) (recommended)
- Python 3.11+
- USB Camera (portrait orientation recommended)

## Installation

```bash
uv init .
uv add opencv-python numpy typer loguru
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

### Advanced Tuning Parameters
If you are still struggling with detection, you can adjust these in `config/config.json`:
- `blur_size`: Size of Gaussian blur (default 5). Higher smooths reflections but may merge balls.
- `morph_kernel_size`: Size of noise removal filter (default 5). 
- `dilation_iterations`: Number of dilation passes (default 1). Helps close holes in the mask.
- `min_circularity`: How round the ball must be (0.0 to 1.0, default 0.6).
- `q`: **Quit** - Close the application.

## Calibration Mode

If `config/zones.json` is missing or if you press `r`, the app enters calibration mode:
1. **IN Zone**: Click and drag to draw a red rectangle at the ball entrance.
2. **OUT Zone**: Click and drag to draw a green rectangle at the ball exit.
3. **HSV Tuning**: Use the sliders in the secondary window to isolate the yellow balls.
4. **Save**: Press **ENTER** to save settings and begin counting.

## Tuning Parameters (`config/config.json`)

| Parameter | Effect |
|-----------|--------|
| `hsv_yellow_lower/upper` | Defines the color range for detection. Tune via GUI sliders for varying light. |
| `min_ball_area` | Minimum pixel area for a contour to be considered a ball. Filters small artifacts. |
| `max_ball_area` | Maximum pixel area. Prevents background objects from being tracked. |
| `min_circularity` | Filters non-round objects (e.g., reflections on wood). 1.0 is a perfect circle. |
| `tracker_max_distance` | Max pixels a ball can move between frames to still be matched to the same ID. |
| `tracker_max_missing_frames` | How many frames a ball can disappear before its ID is deleted. |
| `trail_length` | Number of past positions displayed as a motion trail. |
| `debounce_frames` | Wait time after counting hit before the same ball/ID can be counted again. |

## Known Issues

- **Recording Replays**: If `--record` is used during a video replay, the recording follows the playback state exactly. If you pause the video, the recording also pauses. If you single-step (`.`), the recording only adds that one frame.
- **Resolution Sensitivity**: Detection parameters like `min_ball_area` and `max_ball_area` are calibrated for a specific resolution (typically 1280x720). If switching between Landscape (1280x720) and Portrait (720x1280) videos, or using higher resolution sources, these areas may need to be re-tuned as the balls will appear larger or smaller in pixels.
- **Overlapping Objects**: Clumped balls (touching each other) are currently detected as a single large blob. The tracker uses velocity prediction to maintain IDs, but counting accuracy may drop if balls never separate while passing through a zone (eg. you have a lot of overlapping balls going through at once).

## Contribution Policy

This repository is public and we **welcome community contributions**! 

If you'd like to improve the project, please fork the repository and submit a Pull Request. All PRs are subject to review before being merged. See [CONTRIBUTING.md](CONTRIBUTING.md) for more details.
