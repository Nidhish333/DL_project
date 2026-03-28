from dataclasses import dataclass


@dataclass
class DemoConfig:
    model_name: str = "facebook/detr-resnet-50"
    score_thresh: float = 0.45
    topk: int = 12
    adapt_steps: int = 1
    lr: float = 2e-5
    lambda_geom: float = 0.5
    cfl_alpha: float = 4.0
    cfl_gamma: float = 2.0
    cfl_temp: float = 1.0
    blur_kernel: int = 19
    blur_angle: float = 0.0
    max_frames: int = 120
    frame_stride: int = 2
    device: str = "cuda"
