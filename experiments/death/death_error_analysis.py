"""Extract and visualize representative Death Detect errors for a selected experiment model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.death.death_experiment import (
    CACHE, OUT, STRESS, causal_smooth, handcrafted_features, hog_features,
    load_rows, temporal_masks, transform_images, run_feature_experiments, write_json,
)
from experiments.death.death_final_eval import cnn_arrays, cnn_probabilities, train_death_cnn


def collect_errors(model, images, labels, frames, rows, masks, split, threshold, post, kinds):
    idx = np.where(masks[split])[0]
    errors = []
    for kind in kinds:
        transformed = images[idx] if kind == "clean" else transform_images(images[idx], kind)
        scores = model["predict_scores"](transformed)
        smoothed = causal_smooth(scores, frames[idx], post)
        pred = smoothed >= threshold
        for local, actual, predicted, score in zip(range(len(idx)), labels[idx], pred, smoothed):
            if actual == predicted:
                continue
            errors.append({"kind": kind, "split": split, "global_index": int(idx[local]),
                           "frame": int(frames[idx[local]]), "file": rows[idx[local]]["file"],
                           "expected": int(actual), "predicted": int(predicted),
                           "score": float(score),
                           "error_type": "false_positive" if predicted else "false_negative"})
    return errors


def annotate_tile(image, row):
    tile = cv2.resize(image, (150, 150), interpolation=cv2.INTER_NEAREST)
    color = (0, 80, 255) if row["error_type"] == "false_positive" else (255, 120, 0)
    cv2.rectangle(tile, (0, 0), (149, 149), color, 2)
    cv2.putText(tile, row["kind"][:12], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 0), 1)
    cv2.putText(tile, ("FP" if row["error_type"] == "false_positive" else "FN")+str(row["frame"]), (3, 145), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1)
    return tile


def montage(errors, images, masks, split, output, limit=30):
    # Validation/test error images are regenerated for the exact stress variant.
    tiles = []
    for row in errors[:limit]:
        idx = row["global_index"]
        image = images[idx]
        if row["kind"] != "clean":
            # Use the same deterministic family but not the exact RNG sequence position;
            # the tile is representative, while metrics use the exact batch transform.
            image = transform_images(image[None], row["kind"])[0]
        tiles.append(annotate_tile(image, row))
    if not tiles:
        return None
    width = 6
    while len(tiles) % width:
        tiles.append(np.zeros_like(tiles[0]))
    rows_img = [cv2.hconcat(tiles[i:i+width]) for i in range(0, len(tiles), width)]
    canvas = cv2.vconcat(rows_img)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)
    return str(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_name")
    parser.add_argument("--results", type=Path, default=OUT/"death_final_results.json")
    parser.add_argument("--output", type=Path, default=OUT/"death_error_analysis.json")
    args = parser.parse_args()
    final = json.loads(args.results.read_text())
    matches = [c for c in final["candidates"] if c["name"] == args.model_name]
    if not matches:
        raise SystemExit(f"model not found: {args.model_name}")
    selection = matches[0]["validation_selection"]
    rows = load_rows(); labels = np.asarray([r["label"] for r in rows])
    frames = np.asarray([r["frame"] for r in rows])
    images = np.load(CACHE/"images_uint8.npy")
    masks = temporal_masks(frames, labels)
    if args.model_name.startswith("cnn"):
        from experiments.death.death_final_eval import DeathCNN
        closure = DeathCNN()
        closure.load_state_dict(torch.load(OUT/f"death_{args.model_name}.pt", map_location="cpu"))
        closure.eval()
        model = {"predict_scores": lambda subset: cnn_probabilities(closure, cnn_arrays(subset))}
    else:
        feature_run = run_feature_experiments(images, labels, frames, masks, quick=False)
        found = [m for m in feature_run["_models"] if m["name"] == args.model_name]
        if not found:
            raise SystemExit(f"feature model not found: {args.model_name}")
        model = found[0]
    kinds = ["clean"] + STRESS
    result = {"model": args.model_name, "selection": {k: selection[k] for k in ("postprocess", "threshold")},
              "errors": {}, "montages": {}}
    for split in ["validation", "test"]:
        errors = collect_errors(model, images, labels, frames, rows, masks, split,
                                selection["threshold"], selection["postprocess"], kinds)
        fp = sum(e["error_type"] == "false_positive" for e in errors)
        fn = sum(e["error_type"] == "false_negative" for e in errors)
        # Prioritize high-confidence false positives and low-score false negatives.
        errors.sort(key=lambda e: (e["error_type"] != "false_positive", -e["score"] if e["error_type"] == "false_positive" else e["score"]))
        result["errors"][split] = {"count": len(errors), "false_positive": fp, "false_negative": fn,
                                   "examples": errors[:80]}
        target = OUT/f"death_errors_{args.model_name}_{split}.png"
        result["montages"][split] = montage(errors, images, masks, split, target)
    write_json(args.output, result)
    print("wrote", args.output, result["montages"])


if __name__ == "__main__":
    main()
