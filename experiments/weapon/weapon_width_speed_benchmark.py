"""Controlled same-process CPU inference benchmark for full-width and width-0.75 weapon CNNs."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.weapon.weapon_session_experiment import load_variant
from experiments.weapon.weapon_experiments import OUT
from weapon_lamp_detect.match_data import atomic_json


def measure_pair(models, x, repeats=100):
    """Interleave variants so slow machine-wide drift does not favor either one."""
    with torch.inference_mode():
        for model in models.values():
            for _ in range(10):
                model(x)
        timings = {name: [] for name in models}
        for _ in range(repeats):
            for name, model in models.items():
                tick = time.perf_counter(); model(x)
                timings[name].append((time.perf_counter()-tick)*1e6/len(x))
    return {name: {"median": float(np.median(values)), "p95": float(np.percentile(values, 95)), "repeats": repeats}
            for name, values in timings.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path, default=Path("weapon_cnn/data/session_light_20261216/best.pt"))
    parser.add_argument("--width075", type=Path, default=Path("weapon_cnn/data/session_light_w075_20261216/best.pt"))
    parser.add_argument("--output", type=Path, default=OUT/"width_speed_comparison.json")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    models = {}
    checkpoint = None
    for name, path in [("full_light", args.full), ("width075_light", args.width075)]:
        model, checkpoint = load_variant(path)
        models[name] = model
    result = {"note": "random-input inference-only CPU benchmark; input distribution does not affect conv cost",
              "threads": args.threads, "checkpoints": {"full_light": str(args.full), "width075_light": str(args.width075)}}
    for batch in [1, 8, 40]:
        x = torch.rand(batch, 3, checkpoint["height"], checkpoint["width"])
        measured = measure_pair(models, x)
        for name, metrics in measured.items():
            result.setdefault(name, {})[f"batch{batch}_us_per_crop"] = metrics
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
