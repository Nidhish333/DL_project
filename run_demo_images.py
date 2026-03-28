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
from duo_demo.video_io import ensure_dir
from duo_demo.visualization import draw_predictions, make_side_by_side


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Basic Kaggle-friendly DUO demo on a folder of still images."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input_dir", type=str, help="Directory containing input images.")
    group.add_argument(
        "--images",
        type=str,
        nargs="+",
        help="Explicit list of input image paths.",
    )

    parser.add_argument("--output_dir", type=str, required=True, help="Directory for outputs.")
    parser.add_argument("--model_name", type=str, default="facebook/detr-resnet-50")
    parser.add_argument("--adapt_steps", type=int, default=1)
    parser.add_argument("--topk", type=int, default=12)
    parser.add_argument("--score_thresh", type=float, default=0.45)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lambda_geom", type=float, default=0.5)
    parser.add_argument("--cfl_alpha", type=float, default=4.0)
    parser.add_argument("--cfl_gamma", type=float, default=2.0)
    parser.add_argument("--cfl_temp", type=float, default=1.0)
    parser.add_argument("--blur_kernel", type=int, default=19)
    parser.add_argument("--blur_angle", type=float, default=0.0)
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="Optional cap on number of images to process.",
    )
    return parser.parse_args()



def list_images(input_dir: str | Path) -> List[Path]:
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    paths = [p for p in sorted(input_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not paths:
        raise RuntimeError(f"No supported images found in: {input_dir}")
    return paths



def frame_bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)



def load_image_bgr(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return image



def safe_stem(path: Path, index: int) -> str:
    stem = path.stem.strip().replace(" ", "_")
    return f"{index:03d}_{stem}"



def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    raw_dir = ensure_dir(out_dir / "raw")
    duo_dir = ensure_dir(out_dir / "duo")
    comparison_dir = ensure_dir(out_dir / "comparisons")
    blurred_dir = ensure_dir(out_dir / "blurred_inputs")

    if args.input_dir is not None:
        image_paths = list_images(args.input_dir)
    else:
        image_paths = [Path(p) for p in args.images]
        if not image_paths:
            raise RuntimeError("No input images provided.")

    if args.max_images is not None:
        image_paths = image_paths[: max(0, int(args.max_images))]

    raw_wrapper = DuoDetrWrapper(model_name=args.model_name)
    duo_wrapper = DuoDetrWrapper(model_name=args.model_name)

    raw_adaptor = DuoAdaptor(raw_wrapper, topk=args.topk)
    duo_adaptor = DuoAdaptor(
        duo_wrapper,
        lr=args.lr,
        lambda_geom=args.lambda_geom,
        cfl_alpha=args.cfl_alpha,
        cfl_gamma=args.cfl_gamma,
        cfl_temp=args.cfl_temp,
        topk=args.topk,
    )

    metrics: List[Dict[str, Any]] = []

    for idx, image_path in enumerate(tqdm(image_paths, desc="Processing images")):
        image_bgr = load_image_bgr(image_path)
        blurred_bgr = apply_motion_blur(
            image_bgr,
            kernel_size=args.blur_kernel,
            angle_deg=args.blur_angle,
        )
        blurred_rgb = frame_bgr_to_rgb(blurred_bgr)

        raw_output, raw_stats = raw_adaptor.raw_on_frame(blurred_rgb)
        duo_output, duo_stats = duo_adaptor.adapt_on_frame(blurred_rgb, steps=args.adapt_steps)

        raw_vis = draw_predictions(
            blurred_bgr,
            raw_output,
            title="Blurred input + raw detector",
            score_thresh=args.score_thresh,
        )
        duo_vis = draw_predictions(
            blurred_bgr,
            duo_output,
            title="Blurred input + DUO-style adaptation",
            score_thresh=args.score_thresh,
        )
        comparison = make_side_by_side(raw_vis, duo_vis)

        stem = safe_stem(image_path, idx)
        cv2.imwrite(str(blurred_dir / f"blurred_{stem}.jpg"), blurred_bgr)
        cv2.imwrite(str(raw_dir / f"raw_{stem}.jpg"), raw_vis)
        cv2.imwrite(str(duo_dir / f"duo_{stem}.jpg"), duo_vis)
        cv2.imwrite(str(comparison_dir / f"comparison_{stem}.jpg"), comparison)

        metrics.append(
            {
                "image_index": idx,
                "image_name": image_path.name,
                "image_path": str(image_path),
                "raw": raw_stats,
                "duo": duo_stats,
            }
        )

    summary = {
        "input_dir": args.input_dir,
        "images": [str(p) for p in image_paths],
        "num_images": len(image_paths),
        "settings": vars(args),
        "metrics": metrics,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved outputs to: {out_dir}")
    print(f"- {blurred_dir}")
    print(f"- {raw_dir}")
    print(f"- {duo_dir}")
    print(f"- {comparison_dir}")
    print(f"- {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
