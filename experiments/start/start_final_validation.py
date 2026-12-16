"""Final cross-video and production-baseline validation for Start Detect."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.start.start_baseline_eval import logistic_scores, simple_feature_matrix, simple_features
from experiments.start.start_common import (
    CACHE, OUT, STRESS, frame_metrics, load_gray_images, load_rows, transform_images, write_json,
)
from experiments.start.start_normalized_shape_experiment import normalized_shape_features
from experiments.start.start_shape_stress_experiment import events_for_scores

FINAL_TRIGGERS = {
    "edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
    "edge_enter2_exit3": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 3},
}
BASELINE_TRIGGERS = {
    "production_10x100ms_cooldown120s": {"type": "production", "consecutive": 2, "cooldown_frames": 240},
    "edge_enter2_exit3_no_cooldown": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 3},
}


def fit_normalized(x, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(x, labels)
    return model


def evaluate_candidate(rows, images, labels, videos):
    x_clean = np.load(CACHE/"normalized_features_clean.npy")
    result = {"threshold": .3, "directions": {}}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        model = fit_normalized(x_clean[train], labels[train])
        scores = model.predict_proba(x_clean)[:, 1]
        entry = {"clean_frame": frame_metrics(labels[test], scores[test], .3),
                 "clean_events": events_for_scores(rows, scores, .3, test_video, FINAL_TRIGGERS), "stress": {}}
        for kind in STRESS:
            transformed = transform_images(images[test], kind, seed=200)
            stress_scores = model.predict_proba(normalized_shape_features(transformed))[:, 1]
            full_scores = scores.copy(); full_scores[test] = stress_scores
            entry["stress"][kind] = {"frame": frame_metrics(labels[test], stress_scores, .3),
                                      "events": events_for_scores(rows, full_scores, .3, test_video, FINAL_TRIGGERS)}
        result["directions"][f"{train_video}_to_{test_video}"] = entry
        print("candidate", train_video, "->", test_video, flush=True)
    return result


def evaluate_shipped_baseline(rows, images, labels, videos):
    model = json.load(open(ROOT/"start_detect"/"logistic_model.json"))
    x = simple_feature_matrix(images, "browser")
    scores = logistic_scores(np.asarray(x), model)
    result = {"model": "shipped_logistic_browser", "effective_positive_threshold": .9,
              "note": "production fallback confidence threshold is 0.9; in-domain because the shipped model was trained on rows from both videos",
              "videos": {}, "stress": {}}
    for video in sorted(set(videos)):
        mask = videos == video
        result["videos"][video] = {"clean_frame": frame_metrics(labels[mask], scores[mask], .9),
                                    "clean_events": events_for_scores(rows, scores, .9, video, BASELINE_TRIGGERS)}
    for kind in STRESS:
        transformed = transform_images(images, kind, seed=100)
        stress_scores = logistic_scores(simple_features(transformed, "browser"), model)
        stress_entry = {}
        for video in sorted(set(videos)):
            mask = videos == video
            stress_entry[video] = {"frame": frame_metrics(labels[mask], stress_scores[mask], .9),
                                    "events": events_for_scores(rows, stress_scores, .9, video, BASELINE_TRIGGERS)}
        result["stress"][kind] = stress_entry
        print("baseline stress", kind, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_final_validation.json")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    result = {"candidate": evaluate_candidate(rows, images, labels, videos),
              "shipped_baseline": evaluate_shipped_baseline(rows, images, labels, videos)}
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
