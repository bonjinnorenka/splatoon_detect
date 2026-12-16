"""Export the production weapon CNN to ONNX for static browser inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from weapon_cnn.model import HEIGHT, WIDTH, load_model


def export(checkpoint_path: Path, output_path: Path):
    model, checkpoint = load_model(checkpoint_path)
    example = torch.zeros(1, 3, HEIGHT, WIDTH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        example,
        output_path,
        input_names=["rgb"],
        output_names=["logits"],
        dynamic_axes={"rgb": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        external_data=False,
    )
    metadata = {
        "model_type": "weapon_residual_v1",
        "input_height": HEIGHT,
        "input_width": WIDTH,
        "input_layout": "NCHW RGB float32 0..1",
        "classes": checkpoint["classes"],
        "source_checkpoint": checkpoint_path.name,
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_path, metadata_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "models" / "weapon_cnn.onnx")
    args = parser.parse_args()
    print(export(args.checkpoint, args.output))


if __name__ == "__main__":
    main()
