"""Frame-level weapon-recognition error breakdown for a fixed checkpoint."""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from weapon_cnn.data import verify
from weapon_lamp_detect.match_data import atomic_json
from experiments.weapon.weapon_experiments import clean_arrays, probabilities
from experiments.weapon.weapon_session_experiment import assign_rows, load_variant


def summarize_group(rows, correct, key):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[key(row)].append(bool(correct[i]))
    return {str(k): {"frames": len(v), "accuracy": float(np.mean(v))}
            for k, v in sorted(groups.items(), key=lambda item: str(item[0]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    _, rows = verify(args.dataset)
    selected = [r for r in assign_rows(rows)[args.split]]
    model, checkpoint = load_variant(args.checkpoint)
    classes = checkpoint["classes"]
    selected = [r for r in selected if r["weapon_label"] in classes]
    x, y = clean_arrays(args.dataset, selected, classes, checkpoint["height"], checkpoint["width"])
    probs = probabilities(model, x)
    labels = y.numpy(); order = probs.argsort(1)[:, ::-1]
    correct = order[:, 0] == labels
    top3 = np.array([label in row[:3] for label, row in zip(labels, order)])
    margins = probs[np.arange(len(labels)), order[:, 0]]-probs[np.arange(len(labels)), order[:, 1]]
    conf = probs[np.arange(len(labels)), order[:, 0]]
    confusion = Counter()
    for label, pred in zip(labels, order[:, 0]):
        if label != pred:
            confusion[(classes[int(label)], classes[int(pred)])] += 1
    quality_bins = []
    for row in selected:
        q = row["image_quality"]["weight"]
        quality_bins.append("1.00" if q >= .999 else ("0.95-1.00" if q >= .95 else "<0.95"))
    result = {"checkpoint": str(args.checkpoint), "split": args.split, "frames": len(selected),
              "accuracy": float(correct.mean()), "top3": float(top3.mean()),
              "by_state": summarize_group(selected, correct, lambda r: r["state"]),
              "by_opening_frame_ordinal": summarize_group(selected, correct, lambda r: r["opening_frame_ordinal"]),
              "by_side": summarize_group(selected, correct, lambda r: r["side"]),
              "by_state_and_ordinal": summarize_group(selected, correct, lambda r: f"{r['state']}:{r['opening_frame_ordinal']}"),
              "by_quality_bin": summarize_group([dict(qb=qb) for qb in quality_bins], correct, lambda r: r["qb"]),
              "margin_correct_mean": float(margins[correct].mean()), "margin_error_mean": float(margins[~correct].mean()) if np.any(~correct) else None,
              "confidence_correct_mean": float(conf[correct].mean()), "confidence_error_mean": float(conf[~correct].mean()) if np.any(~correct) else None,
              "top_confusions": [{"expected": a, "predicted": b, "frames": c} for (a, b), c in confusion.most_common(20)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
