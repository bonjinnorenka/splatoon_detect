"""Analyze and visualize residual weapon-recognition errors under a fixed checkpoint."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from weapon_cnn.data import verify
from weapon_lamp_detect.match_data import Catalog, atomic_json
from experiments.weapon.weapon_experiments import (
    STRESS, clean_arrays, probabilities, slot_rows, stress_arrays,
)
from experiments.weapon.weapon_session_experiment import assign_rows, load_variant


def slot_predictions(probs, rows):
    output = []
    for indices in slot_rows(rows):
        indices = sorted(indices, key=lambda i: rows[i]["opening_frame_ordinal"])[:5]
        weights = np.array([max(.02, rows[i]["image_quality"]["weight"]) for i in indices])
        pooled = np.average(probs[indices], weights=weights, axis=0)
        order = np.argsort(-pooled)
        output.append({"indices": indices, "predicted_index": int(order[0]),
                       "second_index": int(order[1]), "margin": float(pooled[order[0]]-pooled[order[1]]),
                       "confidence": float(pooled[order[0]])})
    return output


def annotate(image, text, color):
    tile = cv2.resize(image, (200, 130), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(tile, (0, 0), (199, 129), color, 2)
    for n, line in enumerate(text):
        cv2.putText(tile, line[:31], (3, 14+n*13), cv2.FONT_HERSHEY_SIMPLEX, .34, color, 1)
    return tile


def montage(items, output):
    if not items:
        return None
    tiles = []
    for item in items[:30]:
        row = item["representative_row"]
        image = cv2.imread(str(row["crop_path"]))
        if image is None:
            continue
        color = (0, 80, 255)
        text = [item["kind"], f"E:{item['expected'][:24]}", f"P:{item['predicted'][:24]}",
                f"{row['state']} q{row['image_quality']['weight']:.2f}"]
        tiles.append(annotate(image, text, color))
    if not tiles:
        return None
    width = 5
    while len(tiles) % width:
        tiles.append(np.zeros_like(tiles[0]))
    canvas = cv2.vconcat([cv2.hconcat(tiles[i:i+width]) for i in range(0, len(tiles), width)])
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)
    return str(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    dataset = args.dataset.resolve()
    _, rows = verify(dataset)
    parts = assign_rows(rows)
    model, checkpoint = load_variant(args.checkpoint)
    classes = checkpoint["classes"]
    selected = [r for r in parts[args.split] if r["weapon_label"] in classes]
    for row in selected:
        row["crop_path"] = dataset/row["crop"]
    catalog = Catalog(catalog_path=dataset/"catalog.json")
    result = {"checkpoint": str(args.checkpoint), "split": args.split, "kinds": {}}
    for kind in ["clean"]+STRESS:
        if kind == "clean":
            x, y = clean_arrays(dataset, selected, classes, checkpoint["height"], checkpoint["width"])
        else:
            x, y = stress_arrays(dataset, selected, classes, checkpoint["height"], checkpoint["width"], kind)
        probs = probabilities(model, x)
        predictions = slot_predictions(probs, selected)
        errors = []
        confusion = Counter()
        state_counts = Counter(); quality = []
        for slot in predictions:
            indices = slot["indices"]
            expected_index = int(y[indices[0]].item())
            if expected_index == slot["predicted_index"]:
                continue
            representative = selected[indices[int(np.argmax([r["image_quality"]["weight"] for r in [selected[i] for i in indices]]))]]
            expected = classes[expected_index]; predicted = classes[slot["predicted_index"]]
            state_counts[representative["state"]] += 1; quality.append(representative["image_quality"]["weight"])
            confusion[(expected, predicted)] += 1
            errors.append({"kind": kind, "expected": expected, "predicted": predicted,
                           "expected_class": catalog.entries[expected]["weapon_class"],
                           "predicted_class": catalog.entries[predicted]["weapon_class"],
                           "state": representative["state"], "quality": representative["image_quality"]["weight"],
                           "confidence": slot["confidence"], "margin": slot["margin"],
                           "match_id": representative["match_id"], "side": representative["side"],
                           "slot_index": representative["slot_index"], "crop": representative["crop"],
                           "representative_row": representative})
        errors.sort(key=lambda r: r["margin"])
        same_class = sum(e["expected_class"] == e["predicted_class"] for e in errors)
        result["kinds"][kind] = {
            "slots": len(predictions), "errors": len(errors),
            "same_weapon_class_errors": same_class,
            "state_distribution": dict(state_counts),
            "mean_quality": float(np.mean(quality)) if quality else None,
            "top_confusions": [{"expected": a, "predicted": b, "count": c}
                               for (a, b), c in confusion.most_common(12)],
            "examples": [{k: v for k, v in e.items() if k != "representative_row"} for e in errors[:40]],
        }
        image_path = args.output.parent/f"weapon_errors_{args.split}_{kind}.png"
        result["kinds"][kind]["montage"] = montage(errors, image_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
