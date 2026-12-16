"""Cross-video Start Detect model comparison.

Each direction trains on one source recording and evaluates on the other. This is
used as cross-validation evidence because only two recordings exist; it is not a
fully untouched final test set.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.start.start_baseline_eval import hog_features_batch, hog_feature_matrix, simple_feature_matrix
from experiments.start.start_common import (
    OUT, evaluate_event_sequence, frame_metrics, load_gray_images, load_rows,
    positive_events, timeline_indices, transform_one, write_json,
)


def pixel_features(images, size=32):
    return np.stack([cv2.resize(np.asarray(image), (size, size), interpolation=cv2.INTER_LINEAR).reshape(-1)
                     for image in images]).astype(np.float32)/255.0


def shape_features(images):
    small = np.stack([cv2.resize(np.asarray(image), (32, 32), interpolation=cv2.INTER_LINEAR) for image in images]).astype(np.float32)
    rows = []
    for image in small:
        bright = image >= 200
        dark = image <= 24
        center = bright[6:26, 6:26]
        row_profile = center.mean(axis=1)
        col_profile = center.mean(axis=0)
        gx = image[1:-1, :-2]-image[1:-1, 2:]
        gy = image[:-2, 1:-1]-image[2:, 1:-1]
        edge_density = float(np.mean(np.sqrt(gx*gx+gy*gy) > 50))
        rows.append(np.r_[image.mean(), image.std(), dark.mean(), bright.mean(), center.mean(),
                          edge_density, row_profile, col_profile])
    return np.asarray(rows, dtype=np.float32)


def event_evaluation(rows, all_scores, test_indices, threshold, video):
    frames, mapped_rows, _ = timeline_indices(rows, video)
    scores = np.asarray(all_scores, dtype=np.float64)
    sequence_scores = scores[mapped_rows]
    truth = positive_events(rows, video)
    labels = np.zeros(len(frames), dtype=np.int32)
    frame_to_pos = {frame: i for i, frame in enumerate(frames)}
    for event in truth:
        for frame in range(event["start"], event["end"]+1):
            if frame in frame_to_pos:
                labels[frame_to_pos[frame]] = 1
    triggers = {
        "production_10x100ms_cooldown120s": {"type": "production", "consecutive": 2, "cooldown_frames": 240},
        "edge_enter1_exit2": {"type": "edge", "enter_consecutive": 1, "exit_consecutive": 2},
        "edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
    }
    return {name: {"strict": evaluate_event_sequence(frames, labels, sequence_scores, threshold, truth, trigger, 0),
                   "tolerant": evaluate_event_sequence(frames, labels, sequence_scores, threshold, truth, trigger, 2)}
            for name, trigger in triggers.items()}


def fit_models(train_indices, train_labels, images, simple_canny, simple_browser, hog_x):
    models = {}
    feature_sets = [
        ("simple_canny_logistic", simple_canny, "probability", "balanced"),
        ("simple_canny_logistic_unweighted", simple_canny, "probability", None),
        ("simple_browser_logistic", simple_browser, "probability", "balanced"),
        ("simple_browser_logistic_unweighted", simple_browser, "probability", None),
        ("shape_logistic", shape_features(images), "probability", "balanced"),
        ("shape_logistic_unweighted", shape_features(images), "probability", None),
        ("pixel32_logistic", pixel_features(images, 32), "probability", "balanced"),
        ("pixel32_logistic_unweighted", pixel_features(images, 32), "probability", None),
        ("hog_linear_svc", np.asarray(hog_x), "score", "balanced"),
        ("hog_linear_svc_unweighted", np.asarray(hog_x), "score", None),
    ]
    train_index_list = list(train_indices)
    for name, x, score_kind, class_weight in feature_sets:
        started = time.perf_counter()
        if score_kind == "probability":
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight=class_weight, random_state=42))
        else:
            model = make_pipeline(StandardScaler(), LinearSVC(C=1.0, class_weight=class_weight, random_state=42,
                                                              max_iter=20000, dual="auto"))
        model.fit(x[train_indices], train_labels)
        train_seconds = time.perf_counter()-started
        if score_kind == "probability":
            scores = model.predict_proba(x)[:, 1]
            threshold = .5
        else:
            scores = model.decision_function(x)
            threshold = 0.0
        models[name] = {"scores": scores, "threshold": threshold, "train_seconds": train_seconds}

    # HOG with geometric/photometric positive augmentation. Only train rows are augmented.

    # HOG with geometric/photometric positive augmentation. Only train rows are augmented.
    started = time.perf_counter()
    positive_train = [i for pos, i in enumerate(train_index_list) if train_labels[pos] == 1]
    variants = ["shift2", "shift4", "scale90", "scale110", "dark", "bright", "jpeg30", "downscale50"]
    aug_images = []
    aug_labels = []
    rng = np.random.default_rng(42)
    for index in positive_train:
        for variant in variants:
            aug_images.append(transform_one(np.asarray(images[index]), variant, rng))
            aug_labels.append(1)
    aug_x = hog_features_batch(aug_images) if aug_images else np.empty((0, np.asarray(hog_x).shape[1]), dtype=np.float32)
    x_aug = np.concatenate([np.asarray(hog_x)[train_indices], aug_x])
    y_aug = np.concatenate([train_labels, np.asarray(aug_labels, dtype=np.int32)])
    model = make_pipeline(StandardScaler(), LinearSVC(C=1.0, class_weight="balanced", random_state=42,
                                                      max_iter=20000, dual="auto"))
    model.fit(x_aug, y_aug)
    scores = model.decision_function(np.asarray(hog_x))
    models["hog_linear_svc_posaugmented"] = {"scores": scores, "threshold": 0.0,
                                             "train_seconds": time.perf_counter()-started,
                                             "augmented_train_samples": len(aug_labels)}
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_cross_video_models.json")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    simple_canny = np.asarray(simple_feature_matrix(images, "canny"))
    simple_browser = np.asarray(simple_feature_matrix(images, "browser"))
    hog_x = np.asarray(hog_feature_matrix(images))
    result = {"protocol": "train one recording, evaluate the other recording; default untuned thresholds",
              "directions": {}}
    score_payload = {}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train_indices = np.where(videos == train_video)[0]
        test_indices = np.where(videos == test_video)[0]
        models = fit_models(train_indices, labels[train_indices], images, simple_canny, simple_browser, hog_x)
        direction = {"train_video": train_video, "test_video": test_video,
                     "train_rows": len(train_indices), "train_positives": int(labels[train_indices].sum()),
                     "test_rows": len(test_indices), "test_positives": int(labels[test_indices].sum()), "models": {}}
        for name, item in models.items():
            scores = item["scores"]
            entry = {"threshold": item["threshold"], "train_seconds": item["train_seconds"],
                     "frame_test": frame_metrics(labels[test_indices], scores[test_indices], item["threshold"]),
                     "events_test": event_evaluation(rows, scores, test_indices, item["threshold"], test_video)}
            if "augmented_train_samples" in item:
                entry["augmented_train_samples"] = item["augmented_train_samples"]
            direction["models"][name] = entry
            score_payload[f"{train_video}_to_{test_video}__{name}"] = scores.astype(np.float32)
            print(train_video, "->", test_video, name, entry["frame_test"], flush=True)
        result["directions"][f"{train_video}_to_{test_video}"] = direction
    score_path = args.output.with_name("start_cross_video_scores.npz")
    np.savez_compressed(score_path, **score_payload)
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
