# Kaggle-Friendly Basic DUO Demo

This project is a **small, Kaggle-runnable demonstration** of the core DUO idea:

- reduce **semantic uncertainty** with the paper's **Conjugate Focal Loss**,
- reduce a **geometry surrogate uncertainty** with a lightweight, differentiable box-mask regularizer,
- run **online test-time adaptation** on a short blurred driving video,
- save side-by-side videos for **raw model vs DUO-adapted model**.

## Important scope note

This is **not a faithful MonoFlex/MonoGround port**.

A true MonoFlex/MonoGround DUO reproduction is hard to make Kaggle-friendly because the original repository relies on a much more specialized monocular 3D detection stack, project-specific setup, and custom CUDA components. The DUO repository itself requires **Python 3.9, PyTorch 2.3.1, CUDA 11.8, and DCNv2 compilation**, and its main adaptation entrypoint is `tools/tta_monotta.py`. citeturn987174view0turn214673view0

So this project is intentionally a **basic DUO-style visual demo** optimized for:

- Kaggle compatibility,
- short videos,
- clear side-by-side outputs,
- minimal code.

It uses a modern pretrained **DETR** detector from Hugging Face because it exposes class logits and box predictions directly, which makes the DUO-style adaptation loop easy to implement in a clean notebook/script workflow.

## What is reused from DUO conceptually

The DUO paper jointly optimizes:

- a semantic uncertainty term based on an unsupervised conjugate focal loss, and
- a geometric uncertainty term based on a semantic-aware constraint. fileciteturn2file2L1-L16 fileciteturn2file4L1-L21

This demo keeps the same high-level idea:

- **semantic branch**: the paper's modular **Conjugate Focal Loss**,
- **geometric branch**: a lightweight differentiable surrogate built from predicted boxes, confidence, and image gradients.

The original DUO repository also explicitly publishes the CFLoss module as a drop-in block for broader reuse. citeturn987174view0

## Folder layout

```text
kaggle_duo_demo/
├── README.md
├── requirements.txt
├── run_demo.py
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

## Expected input

Place one short driving video here:

```text
/input/your_video.mp4
```

A 5–10 second clip is ideal.

## What gets generated

```text
/output/
├── raw_blurred.mp4
├── duo_blurred.mp4
├── comparison_blurred.mp4
├── metrics.json
└── sample_frames/
```

## Kaggle setup

In a Kaggle notebook cell:

```bash
!pip install -q -r /kaggle/working/kaggle_duo_demo/requirements.txt
```

Then copy the project into `/kaggle/working/kaggle_duo_demo` and run:

```bash
!python /kaggle/working/kaggle_duo_demo/run_demo.py \
  --video /kaggle/input/your-dataset/your_video.mp4 \
  --output_dir /kaggle/working/output \
  --max_frames 120 \
  --frame_stride 2 \
  --adapt_steps 1 \
  --topk 12
```

## Main arguments

- `--video`: input mp4 path
- `--output_dir`: where outputs are saved
- `--max_frames`: cap frames for quick demo
- `--frame_stride`: process every n-th frame
- `--adapt_steps`: number of online update steps per frame
- `--topk`: number of high-confidence detections used for adaptation
- `--blur_kernel`: motion blur kernel length
- `--blur_angle`: motion blur angle in degrees
- `--score_thresh`: minimum score for visualization

## Suggested demo settings

For a first run on Kaggle GPU:

```bash
--max_frames 80 --frame_stride 2 --adapt_steps 1 --topk 10
```

For slightly stronger DUO effect:

```bash
--max_frames 120 --frame_stride 1 --adapt_steps 2 --topk 12
```

## Output interpretation

- `raw_blurred.mp4`: detector predictions on blurred video without adaptation
- `duo_blurred.mp4`: predictions after online DUO-style adaptation
- `comparison_blurred.mp4`: side-by-side video
- `metrics.json`: framewise summaries including
  - average semantic entropy,
  - CFL loss,
  - geometry surrogate loss,
  - number of kept detections.

These are **demo metrics**, not the paper's official 3D detection metrics. The paper's benchmark metrics require labeled evaluation datasets such as KITTI-C / nuScenes splits. fileciteturn2file2L17-L25

## Minimal Kaggle workflow

1. Upload the project files as a Kaggle Dataset or notebook attachments.
2. Add your short driving video as another dataset.
3. Install requirements.
4. Run `run_demo.py`.
5. Download `comparison_blurred.mp4`.

## Why this is the right compromise

The paper studies DUO for monocular 3D object detection under test-time shifts, and the public repository focuses on MonoFlex/MonoGround branches with a specialized environment. fileciteturn2file1L1-L17 citeturn987174view0turn214673view0

For your current goal, visuals matter more than benchmark fidelity, so this project deliberately prioritizes:

- modern dependencies,
- direct Kaggle execution,
- very small code surface,
- clear raw-vs-DUO comparison.
