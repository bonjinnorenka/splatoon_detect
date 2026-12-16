"""Small fixed-grid scan of score thresholds and edge-trigger settings."""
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

from experiments.start.start_common import OUT, load_gray_images, load_rows, positive_events, timeline_indices, write_json
from experiments.start.start_cross_video_experiment import shape_features
from experiments.start.start_shape_stress_experiment import events_for_scores, fit_augmented_shape


def fit(x, y, class_weight):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight=class_weight, random_state=42))
    return model.fit(x, y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_shape_threshold_scan.json")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    x = shape_features(images)
    thresholds = [.9, .5, .2, .1, .05, .01, .001]
    triggers = {}
    for enter in [1, 2, 3]:
        for exit_ in [1, 2, 3]:
            triggers[f"edge_e{enter}_x{exit_}"] = {"type": "edge", "enter_consecutive": enter, "exit_consecutive": exit_}
    triggers["production_like_no_cooldown"] = {"type": "production", "consecutive": 2, "cooldown_frames": 0}
    result = {"thresholds": thresholds, "directions": {}}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        model_variants = {
            "balanced": fit(x[train], labels[train], "balanced"),
            "unweighted": fit(x[train], labels[train], None),
            "balanced_positive_augmented": fit_augmented_shape(train, labels[train], images),
        }
        direction = {}
        for model_name, model in model_variants.items():
            scores = model.predict_proba(x)[:, 1]
            rows_out = []
            for threshold in thresholds:
                events = events_for_scores(rows, scores, threshold, test_video, triggers)
                for trigger_name, values in events.items():
                    strict = values["strict"]
                    rows_out.append({"threshold": threshold, "trigger": trigger_name,
                                     "precision": strict["precision"], "recall": strict["recall"], "f1": strict["f1"],
                                     "matched": strict["matched"], "truth_events": strict["truth_events"],
                                     "false_positive_events": strict["false_positive_events"],
                                     "missed_events": strict["missed_events"], "duplicate_events": strict["duplicate_events"],
                                     "mean_delay_frames": strict["mean_delay_frames"],
                                     "max_delay_frames": strict["max_delay_frames"],
                                     "detections": strict["detections"]})
            direction[model_name] = rows_out
        result["directions"][f"{train_video}_to_{test_video}"] = direction
        print("done", train_video, "->", test_video, flush=True)
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
