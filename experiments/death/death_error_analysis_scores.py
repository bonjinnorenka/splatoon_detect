"""Create Death Detect error examples from saved HOG+RBF validation/test scores."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.death.death_experiment import CACHE, OUT, causal_smooth, load_rows, temporal_masks, transform_images, write_json


def annotate(image, row):
    tile = cv2.resize(image, (150, 150), interpolation=cv2.INTER_NEAREST)
    color = (0, 80, 255) if row["error_type"] == "false_positive" else (255, 120, 0)
    cv2.rectangle(tile, (0, 0), (149, 149), color, 2)
    cv2.putText(tile, row["kind"][:12], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 0), 1)
    cv2.putText(tile, f"{'FP' if row['error_type']=='false_positive' else 'FN'} {row['frame']} s{row['score']:.2f}",
                (3, 145), cv2.FONT_HERSHEY_SIMPLEX, .34, color, 1)
    return tile


def montage(errors, images, output, limit=30):
    tiles = []
    for row in errors[:limit]:
        image = images[row["global_index"]]
        if row["kind"] != "clean":
            image = transform_images(image[None], row["kind"])[0]
        tiles.append(annotate(image, row))
    if not tiles:
        return None
    width = 6
    while len(tiles) % width:
        tiles.append(np.zeros_like(tiles[0]))
    canvas = cv2.vconcat([cv2.hconcat(tiles[i:i+width]) for i in range(0, len(tiles), width)])
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)
    return str(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", type=Path, default=OUT/"death_deploy_postprocess.json")
    parser.add_argument("--scores", type=Path, default=OUT/"death_hog_rbf_scores.npz")
    parser.add_argument("--output", type=Path, default=OUT/"death_error_analysis.json")
    parser.add_argument("--params", type=Path, help="optional params JSON with threshold/postprocess instead of deploy JSON")
    parser.add_argument("--name", default="hog_rbf", help="output montage filename prefix")
    args = parser.parse_args()
    if args.params:
        selection = json.loads(args.params.read_text())
    else:
        deploy = json.loads(args.deploy.read_text())
        selection = deploy["selection"]
    z = np.load(args.scores)
    rows = load_rows(); labels_all = np.asarray([r["label"] for r in rows])
    frames_all = np.asarray([r["frame"] for r in rows])
    images = np.load(CACHE/"images_uint8.npy")
    masks = temporal_masks(frames_all, labels_all)
    result = {"selection": {"postprocess": selection["postprocess"], "threshold": selection["threshold"]}, "splits": {}}
    kinds = ["clean"]+sorted(key[len("test_"):] for key in z.files
                             if key.startswith("test_") and key not in {"test_frames", "test_labels", "test_clean"})
    for split in ["validation", "test"]:
        labels = z[f"{split}_labels"]; frames = z[f"{split}_frames"]
        split_indices = np.where(masks[split])[0]
        all_errors = []
        for kind in kinds:
            scores = z[f"{split}_{kind}"]
            smoothed = causal_smooth(scores, frames, selection["postprocess"])
            pred = smoothed >= selection["threshold"]
            for local, actual, predicted, score in zip(range(len(labels)), labels, pred, smoothed):
                if actual == predicted:
                    continue
                global_index = int(split_indices[local])
                all_errors.append({"kind": kind, "frame": int(frames[local]), "global_index": global_index,
                                   "file": rows[global_index]["file"], "expected": int(actual),
                                   "predicted": int(predicted), "score": float(score),
                                   "error_type": "false_positive" if predicted else "false_negative"})
        fp = sum(e["error_type"] == "false_positive" for e in all_errors)
        fn = len(all_errors)-fp
        # high-score FPs and low-score FNs are the most actionable examples
        all_errors.sort(key=lambda e: (e["error_type"] != "false_positive",
                                       -e["score"] if e["error_type"] == "false_positive" else e["score"]))
        image_path = args.output.parent/f"death_errors_{args.name}_{split}.png"
        result["splits"][split] = {"errors": len(all_errors), "false_positive": fp, "false_negative": fn,
                                   "examples": all_errors[:80], "montage": montage(all_errors, images, image_path)}
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
