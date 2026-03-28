from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from tqdm import tqdm

from duo_demo.adaptation import DuoAdaptor
from duo_demo.blur import apply_motion_blur
from duo_demo.detector import DuoDetrWrapper
from duo_demo.video_io import ensure_dir, read_video_frames, write_video
from duo_demo.visualization import draw_predictions, make_side_by_side, save_sample_frames



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Basic Kaggle-friendly DUO demo on a short blurred driving video.")
    parser.add_argument("--video", type=str, required=True, help="Path to input video.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for outputs.")
    parser.add_argument("--model_name", type=str, default="facebook/detr-resnet-50")
    parser.add_argument("--max_frames", type=int, default=120)
    parser.add_argument("--frame_stride", type=int, default=2)
    parser.add_argument("--adapt_steps", type=int, default=1)
    parser.add_argument("--topk", type=int, default=12)
    parser.add_argument("--score_thresh", type=float, default=0.45)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lambda_geom", type=float, default=0.5)
    parser.add_argument("--cfl_alpha", type=float, default=4.0)
    parser.add_argument("--cfl_gamma", type=float, default=2.0)
    parser.add_argument("--cfl_temp", type=float, default=1.0)
    parser.add_argument("--blur_kernel", type=int, default=25)
    parser.add_argument("--blur_angle", type=float, default=0.0)
    parser.add_argument("--sample_frame_count", type=int, default=6)
    return parser.parse_args()



def frame_bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)



def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    sample_dir = ensure_dir(out_dir / "sample_frames")

    frames_bgr, fps = read_video_frames(args.video, max_frames=args.max_frames, frame_stride=args.frame_stride)
    if not frames_bgr:
        raise RuntimeError("No frames loaded from input video.")

    blurred_frames_bgr = [apply_motion_blur(f, kernel_size=args.blur_kernel, angle_deg=args.blur_angle) for f in frames_bgr]

    raw_wrapper = DuoDetrWrapper(model_name=args.model_name)
    duo_wrapper = DuoDetrWrapper(model_name=args.model_name)
    duo_adaptor = DuoAdaptor(
        duo_wrapper,
        lr=args.lr,
        lambda_geom=args.lambda_geom,
        cfl_alpha=args.cfl_alpha,
        cfl_gamma=args.cfl_gamma,
        cfl_temp=args.cfl_temp,
        topk=args.topk,
    )

    raw_video_frames: List[np.ndarray] = []
    duo_video_frames: List[np.ndarray] = []
    comparison_frames: List[np.ndarray] = []
    metrics: List[Dict[str, Any]] = []

    raw_adaptor = DuoAdaptor(raw_wrapper, topk=args.topk)

    for idx, blurred_bgr in enumerate(tqdm(blurred_frames_bgr, desc="Processing frames")):
        blurred_rgb = frame_bgr_to_rgb(blurred_bgr)

        raw_output, raw_stats = raw_adaptor.raw_on_frame(blurred_rgb)
        duo_output, duo_stats = duo_adaptor.adapt_on_frame(blurred_rgb, steps=args.adapt_steps)

        raw_vis = draw_predictions(blurred_bgr, raw_output, title="Blurred input + raw detector", score_thresh=args.score_thresh)
        duo_vis = draw_predictions(blurred_bgr, duo_output, title="Blurred input + DUO-style adaptation", score_thresh=args.score_thresh)
        side = make_side_by_side(raw_vis, duo_vis)

        raw_video_frames.append(raw_vis)
        duo_video_frames.append(duo_vis)
        comparison_frames.append(side)

        metrics.append(
            {
                "frame_index": idx,
                "raw": raw_stats,
                "duo": duo_stats,
            }
        )

    write_video(out_dir / "raw_blurred.mp4", raw_video_frames, fps=fps)
    write_video(out_dir / "duo_blurred.mp4", duo_video_frames, fps=fps)
    write_video(out_dir / "comparison_blurred.mp4", comparison_frames, fps=fps)

    sample_count = min(args.sample_frame_count, len(comparison_frames))
    if sample_count > 0:
        chosen = np.linspace(0, len(comparison_frames) - 1, sample_count).astype(int).tolist()
        save_sample_frames([comparison_frames[i] for i in chosen], sample_dir, prefix="comparison")

    summary = {
        "video": args.video,
        "num_frames": len(frames_bgr),
        "fps": fps,
        "settings": vars(args),
        "metrics": metrics,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved outputs to: {out_dir}")
    print(f"- {out_dir / 'raw_blurred.mp4'}")
    print(f"- {out_dir / 'duo_blurred.mp4'}")
    print(f"- {out_dir / 'comparison_blurred.mp4'}")
    print(f"- {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
