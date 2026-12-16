"""Evaluate the pre-patch raw-pixel logistic Death Detect production pipeline.

This is a baseline of the originally shipped artifacts, including the JavaScript nearest-
neighbor resize mismatch.  The shipped model was trained with a random frame
split, so these temporal-split numbers are not a clean generalization estimate;
they are provided as the reference point for the production regression.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.death.death_experiment import (
    CACHE, OUT, STRESS, binary_metrics, event_metrics, load_rows,
    production_event_metrics, state_machine_event_metrics, temporal_masks, transform_images, write_json,
)

PRODUCTION_STRESS = ["shift3", "scale90", "scale110", "jpeg25", "combined"]


def raw_features(images, interpolation):
    out = []
    for image in images:
        small = cv2.resize(image, (64, 64), interpolation=interpolation)
        out.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1))
    return np.asarray(out, np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"death_production_baseline.json")
    args = parser.parse_args()
    rows = load_rows(); labels = np.asarray([r["label"] for r in rows])
    frames = np.asarray([r["frame"] for r in rows])
    images = np.load(CACHE/"images_uint8.npy")
    masks = temporal_masks(frames, labels)
    model = joblib.load(Path(__file__).resolve().parents[2]/"death_detect"/"death_detection_model.pkl")
    scaler = joblib.load(Path(__file__).resolve().parents[2]/"death_detect"/"death_detection_scaler.pkl")
    result = {"warning": "shipped model was trained under random frame splitting; temporal validation/test are reference numbers, not leakage-free generalization",
              "preprocessing_note": "linear matches Python training; nearest matches the pre-patch death_detection.js preprocessImage",
              "production_settings": {"threshold": .9, "consecutive": 2, "cooldown_frames": 100},
              "state_machine_settings": {"threshold": .9, "enter_consecutive": 1, "exit_consecutive": 3},
              "variants": {}}
    for interp_name, interpolation in [("linear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)]:
        variant = {}
        for split in ["validation", "test"]:
            idx = np.where(masks[split])[0]
            split_result = {}
            for kind in ["clean"]+PRODUCTION_STRESS:
                transformed = images[idx] if kind == "clean" else transform_images(images[idx], kind)
                tick = time.perf_counter()
                x = raw_features(transformed, interpolation)
                preprocess_seconds = time.perf_counter()-tick
                tick = time.perf_counter()
                scores = model.predict_proba(scaler.transform(x))[:, 1]
                predict_seconds = time.perf_counter()-tick
                frame_results = {}
                for threshold in [.5, .9]:
                    pred = scores >= threshold
                    frame_results[str(threshold)] = {"frame": binary_metrics(labels[idx], pred, scores),
                                                     "event": event_metrics(frames[idx], labels[idx], pred)}
                production = production_event_metrics(frames[idx], labels[idx], scores,
                                                      threshold=.9, consecutive=2, cooldown_frames=100)
                no_cooldown = production_event_metrics(frames[idx], labels[idx], scores,
                                                       threshold=.9, consecutive=2, cooldown_frames=0)
                state_machine = state_machine_event_metrics(frames[idx], labels[idx], scores,
                                                            threshold=.9, enter_consecutive=1,
                                                            exit_consecutive=3)
                split_result[kind] = {"thresholds": frame_results, "production": production,
                                      "production_no_cooldown": no_cooldown,
                                      "state_machine": state_machine,
                                      "preprocess_us_per_frame": preprocess_seconds*1e6/len(idx),
                                      "model_predict_us_per_frame": predict_seconds*1e6/len(idx)}
                del x
            variant[split] = split_result
        result["variants"][interp_name] = variant
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
