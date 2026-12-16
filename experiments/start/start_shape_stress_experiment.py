"""Stress and ablation experiments for the cheap shape-feature start detector."""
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

from experiments.start.start_common import (
    OUT, STRESS, evaluate_event_sequence, frame_metrics, load_gray_images, load_rows,
    positive_events, timeline_indices, transform_images, transform_one, write_json,
)
from experiments.start.start_cross_video_experiment import shape_features


def events_for_scores(rows, scores, threshold, video, triggers=None):
    frames, mapped_rows, _ = timeline_indices(rows, video)
    sequence_scores = np.asarray(scores)[mapped_rows]
    truth = positive_events(rows, video)
    labels = np.zeros(len(frames), dtype=np.int32)
    positions = {frame: i for i, frame in enumerate(frames)}
    for event in truth:
        for frame in range(event["start"], event["end"]+1):
            if frame in positions:
                labels[positions[frame]] = 1
    triggers = triggers or {
        "production_10x100ms_cooldown120s": {"type": "production", "consecutive": 2, "cooldown_frames": 240},
        "edge_enter1_exit2": {"type": "edge", "enter_consecutive": 1, "exit_consecutive": 2},
        "edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
    }
    return {name: {"strict": evaluate_event_sequence(frames, labels, sequence_scores, threshold, truth, trigger, 0),
                   "tolerant": evaluate_event_sequence(frames, labels, sequence_scores, threshold, truth, trigger, 2)}
            for name, trigger in triggers.items()}


def fit_shape(x, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(x, labels)
    return model


def fit_augmented_shape(indices, labels, images):
    variants = ["shift2", "shift4", "scale90", "scale110", "dark", "bright", "jpeg30", "downscale50"]
    rng = np.random.default_rng(42)
    fit_images = [np.asarray(images[i]) for i in indices]
    fit_labels = list(labels)
    for i, label in zip(indices, labels):
        if label != 1:
            continue
        for variant in variants:
            fit_images.append(transform_one(np.asarray(images[i]), variant, rng))
            fit_labels.append(1)
    x = shape_features(np.asarray(fit_images, dtype=np.uint8))
    return fit_shape(x, np.asarray(fit_labels))


def summarize_feature_slices(x):
    return {"full": x, "global_only": x[:, :6], "spatial_only": x[:, 4:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_shape_stress.json")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    x_all = shape_features(images)
    result = {"threshold": .5, "directions": {}}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        direction = {}
        variants = {}
        for suffix, xslice in summarize_feature_slices(x_all).items():
            model = fit_shape(xslice[train], labels[train])
            variants[f"shape_{suffix}"] = (model, xslice)
        aug_model = fit_augmented_shape(train, labels[train], images)
        variants["shape_full_positive_augmented"] = (aug_model, x_all)
        for name, (model, x) in variants.items():
            scores = model.predict_proba(x)[:, 1]
            entry = {"clean_frame": frame_metrics(labels[test], scores[test], .5),
                     "clean_events": events_for_scores(rows, scores, .5, test_video), "stress": {}}
            for kind in STRESS:
                transformed = transform_images(images[test], kind, seed=200)
                tx_full = shape_features(transformed)
                if x.shape[1] == 6:
                    tx = tx_full[:, :6]
                elif x.shape[1] == x_all.shape[1]-4:
                    tx = tx_full[:, 4:]
                else:
                    tx = tx_full
                stress_scores = model.predict_proba(tx)[:, 1]
                entry["stress"][kind] = {"frame": frame_metrics(labels[test], stress_scores, .5)}
                # Event sequences need scores for every reconstructed timeline row. Fill only
                # observed test rows; missing rows use the forward-filled observed row by construction.
                full_scores = np.asarray(scores).copy()
                full_scores[test] = stress_scores
                entry["stress"][kind]["events"] = events_for_scores(rows, full_scores, .5, test_video,
                                                                    {"edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
                                                                     "edge_enter1_exit2": {"type": "edge", "enter_consecutive": 1, "exit_consecutive": 2}})
            direction[name] = entry
            print(train_video, "->", test_video, name, entry["clean_frame"], flush=True)
        result["directions"][f"{train_video}_to_{test_video}"] = direction
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
