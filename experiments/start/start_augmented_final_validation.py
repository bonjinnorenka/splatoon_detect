"""Full stress validation for shift-augmented normalized-shape candidates."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.start.start_common import CACHE, OUT, STRESS, frame_metrics, load_gray_images, load_rows, transform_images, write_json
from experiments.start.start_normalized_shape_experiment import normalized_shape_features
from experiments.start.start_shape_stress_experiment import events_for_scores

CAPTURE_AUGMENT = ["shift2", "scale90", "scale110", "dark", "bright"]
THRESHOLDS = [.45, .35, .3]
TRIGGERS = {"edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
            "edge_enter2_exit3": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 3}}


def fit(x, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(x, labels)
    return model


def scan(rows, scores, test_video):
    return {str(th): {name: value["strict"] for name, value in events_for_scores(rows, scores, th, test_video, TRIGGERS).items()}
            for th in THRESHOLDS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_augmented_final_validation.json")
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    args = parser.parse_args()
    THRESHOLDS[:] = args.thresholds
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    x_clean = np.load(CACHE/"normalized_features_clean.npy")
    train_cache = {kind: np.load(CACHE/f"normalized_features_{kind}.npy") for kind in CAPTURE_AUGMENT}
    train_cache["shift4"] = np.load(CACHE/"normalized_features_shift4_trainseed.npy")
    train_cache["combined_random"] = np.load(CACHE/"normalized_features_combined_random_trainseed.npy")
    augment_sets = {
        "joint_capture_shift4": CAPTURE_AUGMENT+["shift4"],
        "joint_capture_shift4_combinedrandom": CAPTURE_AUGMENT+["shift4", "combined_random"],
    }
    result = {"thresholds": THRESHOLDS, "directions": {}}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        models = {}
        for name, kinds in augment_sets.items():
            x_train = np.concatenate([x_clean[train]]+[train_cache[kind][train] for kind in kinds], axis=0)
            y_train = np.tile(labels[train], len(kinds)+1)
            models[name] = fit(x_train, y_train)
        stress_x = {kind: normalized_shape_features(transform_images(images[test], kind, seed=200)) for kind in STRESS}
        direction = {}
        for name, model in models.items():
            scores = model.predict_proba(x_clean)[:, 1]
            entry = {"clean_frame_by_threshold": {str(th): frame_metrics(labels[test], scores[test], th) for th in THRESHOLDS},
                     "clean_events": scan(rows, scores, test_video), "stress": {}}
            for kind, tx in stress_x.items():
                stress_scores = model.predict_proba(tx)[:, 1]
                full_scores = scores.copy(); full_scores[test] = stress_scores
                entry["stress"][kind] = {"frame_by_threshold": {str(th): frame_metrics(labels[test], stress_scores, th) for th in THRESHOLDS},
                                          "events": scan(rows, full_scores, test_video)}
            direction[name] = entry
            print(train_video, "->", test_video, name, flush=True)
        result["directions"][f"{train_video}_to_{test_video}"] = direction
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
