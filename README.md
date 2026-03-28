# DUO Demonstration Project

This project is a demonstration of **DUO-style test-time adaptation** for object detection under blur.

It supports two modes:

1. **Video demo**  
   Runs on a traffic video, applies motion blur, and compares:
   - blurred input + raw detector
   - blurred input + DUO-style adaptation

2. **Image demo**  
   Runs on a small set of images, applies motion blur, and saves:
   - blurred input
   - raw detector output
   - DUO-style output
   - side-by-side comparison

---

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── run_demo.py
├── run_demo_images.py
└── duo_demo/
    ├── __init__.py
    ├── adaptation.py
    ├── blur.py
    ├── config.py
    ├── detector.py
    ├── duo_losses.py
    ├── video_io.py
    └── visualization.py
```

---

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run the Video Demo

```bash
python run_demo.py \
  --video path/to/video.mp4 \
  --output_dir output \
  --max_frames 150 \
  --frame_stride 1 \
  --adapt_steps 1 \
  --topk 12
```

### Arguments

- `--video`  
  Path to the input video file.

- `--output_dir`  
  Folder where outputs will be saved.

- `--max_frames`  
  Maximum number of frames to process.

- `--frame_stride`  
  Process every `n`-th frame.  
  `1` means every frame, `2` means every second frame.

- `--adapt_steps`  
  Number of DUO-style adaptation steps per frame.

- `--topk`  
  Maximum number of detections to visualize per frame.

### Video Outputs

Typical outputs include:

- `raw_blurred.mp4`
- `duo_blurred.mp4`
- `comparison_blurred.mp4`
- `metrics.json`

---

## Run the Image Demo

```bash
python run_demo_images.py \
  --images path/to/image1.jpg path/to/image2.jpg \
  --output_dir output_images \
  --adapt_steps 1 \
  --topk 8 \
  --blur_kernel 7 \
  --blur_angle 10
```

### Arguments

- `--images`  
  One or more image paths.

- `--output_dir`  
  Folder where outputs will be saved.

- `--adapt_steps`  
  Number of DUO-style adaptation steps per image.

- `--topk`  
  Maximum number of detections to visualize per image.

- `--blur_kernel`  
  Motion blur kernel size. Larger values produce stronger blur.

- `--blur_angle`  
  Motion blur direction in degrees.

### Image Outputs

Typical outputs include:

- `blurred_inputs/`
- `raw/`
- `duo/`
- `comparisons/`
- `metrics.json`

---

## Example Commands

### Video

```bash
python run_demo.py --video clip.mp4 --output_dir output
```

### Images

```bash
python run_demo_images.py --images image1.jpg image2.jpg --output_dir output_images
```
