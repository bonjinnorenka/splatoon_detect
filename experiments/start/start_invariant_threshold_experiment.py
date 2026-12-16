"""Threshold/event scan for brightness-invariant shape Start Detect variants."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.start.start_common import (
    CACHE, OUT, STRESS, frame_metrics, load_gray_images, load_rows, transform_images, write_json,
)
from experiments.start.start_normalized_shape_experiment import contrast_shape_features, normalized_shape_features
from experiments.start.start_shape_stress_experiment import events_for_scores

FEATURES = {"normalized": normalized_shape_features, "contrast": contrast_shape_features}
CAPTURE_AUGMENT = ["shift2", "scale90", "scale110", "dark", "bright"]
THRESHOLDS = [.5, .2, .1, .05, .01]
TRIGGERS = {"edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
            "edge_enter2_exit3": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 3}}


def fit(x, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(x, labels)
    return model


def cached_features(images, kind, feature_name, feature_fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE/f"{feature_name}_features_{kind}.npy"
    if path.exists():
        return np.load(path)
    source = images if kind == "clean" else transform_images(images, kind, seed=500)
    start = time.time()
    x = feature_fn(source)
    np.save(path, x)
    print("cached", feature_name, kind, round(time.time()-start, 2), flush=True)
    return x


def scan_events(rows, scores, test, test_video):
    out = {}
    for threshold in THRESHOLDS:
        events = events_for_scores(rows, scores, threshold, test_video, TRIGGERS)
        out[str(threshold)] = {name: value["strict"] for name, value in events.items()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_invariant_threshold.json")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    result = {"thresholds": THRESHOLDS, "directions": {}}
    stress_features = {}
    caches = {}
    for feature_name, feature_fn in FEATURES.items():
        caches[feature_name] = {kind: cached_features(images, kind, feature_name, feature_fn)
                                for kind in ["clean"]+CAPTURE_AUGMENT}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        direction = {}
        for feature_name, feature_fn in FEATURES.items():
            x_clean = caches[feature_name]["clean"]
            variants = {}
            start = time.time()
            variants[f"{feature_name}_unaugmented"] = fit(x_clean[train], labels[train])
            xs = [x_clean[train]] + [caches[feature_name][kind][train] for kind in CAPTURE_AUGMENT]
            x_train = np.concatenate(xs, axis=0)
            y_train = np.tile(labels[train], len(CAPTURE_AUGMENT)+1)
            variants[f"{feature_name}_joint_capture"] = fit(x_train, y_train)
            print(train_video, feature_name, "fit total", round(time.time()-start, 2), flush=True)
            for model_name, model in variants.items():
                scores = model.predict_proba(x_clean)[:, 1]
                entry = {"clean_frame_by_threshold": {}, "clean_events": scan_events(rows, scores, test, test_video), "stress": {}}
                for threshold in THRESHOLDS:
                    entry["clean_frame_by_threshold"][str(threshold)] = frame_metrics(labels[test], scores[test], threshold)
                for kind in STRESS:
                    stress_key = (feature_name, test_video, kind)
                    if stress_key not in stress_features:
                        transformed = transform_images(images[test], kind, seed=200)
                        stress_features[stress_key] = feature_fn(transformed)
                    stress_scores = model.predict_proba(stress_features[stress_key])[:, 1]
                    full_scores = np.asarray(scores).copy()
                    full_scores[test] = stress_scores
                    stress_entry = {"frame_by_threshold": {}, "events": scan_events(rows, full_scores, test, test_video)}
                    for threshold in THRESHOLDS:
                        stress_entry["frame_by_threshold"][str(threshold)] = frame_metrics(labels[test], stress_scores, threshold)
                    entry["stress"][kind] = stress_entry
                direction[model_name] = entry
                print(train_video, "->", test_video, model_name, entry["clean_frame_by_threshold"]["0.5"], flush=True)
        result["directions"][f"{train_video}_to_{test_video}"] = direction
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
