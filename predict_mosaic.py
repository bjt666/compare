"""Predict a full GF scene with a checkpoint from the comparison project."""

import importlib
import json
from pathlib import Path

import torch

from mosaic import mosaic_parser, predict_raster
from train import MODELS, inference_logits, resize_scores, scale_input


def main() -> None:
    parser = mosaic_parser()
    parser.add_argument("--config", type=Path, help="Run config.json if the checkpoint was moved")
    args = parser.parse_args()
    config_path = args.config
    if config_path is None:
        run_dir = args.checkpoint.parent
        if run_dir.name == "checkpoints":
            run_dir = run_dir.parent
        config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_name = config["model"]
    if model_name not in MODELS:
        parser.error(f"Unsupported comparison model: {model_name}")
    input_scale = config["input_scale"]
    if input_scale not in (1, 2) or config["metric_grid"] != "native":
        parser.error("Expected 1× or 2× input and a native output grid.")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select a GPU instance or pass --device cpu.")
    adapter = importlib.import_module(f"bench_models.{model_name}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = adapter.build(False, None)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    del checkpoint

    def forward(images):
        logits = inference_logits(adapter, model(scale_input(images, input_scale)))
        native_grid = images[:, 0]
        return resize_scores(logits, native_grid)

    for path in predict_raster(args, config["band_indices_zero_based"], config["normalization_mean"],
                               config["normalization_std"], device, forward):
        print(path)


if __name__ == "__main__":
    main()
