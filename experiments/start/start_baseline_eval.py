"""Leakage-aware baseline evaluation for the shipped Start Detect models."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"start_detect"))
sys.path.insert(0, str(ROOT))

from hog_svm_predictor import HOGSVMImagePredictor, extract_hog_features
from experiments.start.start_common import (
    CACHE, OUT, STRESS, evaluate_event_sequence, frame_metrics, load_gray_images, load_rows,
    positive_events, timeline_indices, transform_images, write_json,
)


def resize32(images):
    return np.stack([cv2.resize(np.asarray(image), (32, 32), interpolation=cv2.INTER_LINEAR) for image in images])


def simple_features(images, edge_impl="canny"):
    small = resize32(images).astype(np.float32)
    features = []
    for image in small:
        if edge_impl == "canny":
            edge_density = float(np.sum(cv2.Canny(image.astype(np.uint8), 50, 150) > 0)/image.size)
        elif edge_impl == "browser":
            gx = image[1:-1, :-2]-image[1:-1, 2:]
            gy = image[:-2, 1:-1]-image[2:, 1:-1]
            edge_density = float(np.sum(np.sqrt(gx*gx+gy*gy) > 50)/image.size)
        else:
            raise ValueError(edge_impl)
        hist, _ = np.histogram(image, bins=8, range=(0, 256))
        hist = hist.astype(np.float32)/max(1, hist.sum())
        features.append(np.r_[image.mean(), image.std(), image.min(), image.max(), edge_density, hist])
    return np.asarray(features, dtype=np.float32)


def simple_feature_matrix(images, edge_impl):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE/f"simple_{edge_impl}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    x = simple_features(images, edge_impl)
    np.save(path, x)
    return np.load(path, mmap_mode="r")


def hog_feature_matrix(images):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE/"hog_features.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    x = np.asarray(Parallel(n_jobs=8)(delayed(extract_hog_features)(np.asarray(image)) for image in images), dtype=np.float32)
    np.save(path, x)
    return np.load(path, mmap_mode="r")


def hog_features_batch(images):
    return np.asarray(Parallel(n_jobs=8)(delayed(extract_hog_features)(np.asarray(image)) for image in images), dtype=np.float32)


def logistic_scores(x, model):
    weights = np.asarray(model["weights"], dtype=np.float64)
    means = np.asarray(model["scaler"]["means"], dtype=np.float64)
    stds = np.asarray(model["scaler"]["stds"], dtype=np.float64)
    scaled = (x-means)/np.where(stds == 0, 1.0, stds)
    z = scaled@weights+float(model["bias"])
    return 1/(1+np.exp(-z))


def event_evaluation(rows, scores, threshold, video):
    frames, mapped_rows, _ = timeline_indices(rows, video)
    score_by_row = np.asarray(scores, dtype=np.float64)
    sequence_scores = score_by_row[mapped_rows]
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


def evaluate_clean(rows, images):
    labels = np.asarray([r["label"] for r in rows])
    videos = np.asarray([r["video"] for r in rows])
    logistic_model = __import__("json").load(open(ROOT/"start_detect"/"logistic_model.json"))
    hog = HOGSVMImagePredictor().load_pickle(ROOT/"start_detect"/"hog_svm_model.pkl")
    hog_x = hog_feature_matrix(images)
    hog_scores = hog.decision_function_from_features(np.asarray(hog_x))
    models = {}
    for edge_impl in ["canny", "browser"]:
        x = simple_feature_matrix(images, edge_impl)
        models[f"shipped_logistic_{edge_impl}"] = {"scores": logistic_scores(np.asarray(x), logistic_model), "threshold": .5}
    models["shipped_hog_linear_svm"] = {"scores": hog_scores, "threshold": float(hog.decision_threshold)}

    result = {"protocol": "observed-frame metrics plus reconstructed 0.5s frame-index event simulation",
              "models": {}, "videos": {}}
    for name, item in models.items():
        scores = item["scores"]; threshold = item["threshold"]
        model_result = {"threshold": threshold, "frame_by_video": {}, "events": {}}
        for video in sorted(set(videos)):
            mask = videos == video
            model_result["frame_by_video"][video] = frame_metrics(labels[mask], scores[mask], threshold)
            model_result["events"][video] = event_evaluation(rows, scores, threshold, video)
        model_result["frame_all"] = frame_metrics(labels, scores, threshold)
        result["models"][name] = model_result
    result["videos"] = {video: {"positive_events": positive_events(rows, video)} for video in sorted(set(videos))}
    return result


def evaluate_stress(rows, images):
    labels = np.asarray([r["label"] for r in rows])
    logistic_model = __import__("json").load(open(ROOT/"start_detect"/"logistic_model.json"))
    hog = HOGSVMImagePredictor().load_pickle(ROOT/"start_detect"/"hog_svm_model.pkl")
    result = {}
    for kind in STRESS:
        transformed = transform_images(images, kind, seed=100)
        item = {}
        for edge_impl in ["canny", "browser"]:
            scores = logistic_scores(simple_features(transformed, edge_impl), logistic_model)
            item[f"shipped_logistic_{edge_impl}"] = frame_metrics(labels, scores, .5)
        hog_x = hog_features_batch(transformed)
        hog_scores = hog.decision_function_from_features(hog_x)
        item["shipped_hog_linear_svm"] = frame_metrics(labels, hog_scores, float(hog.decision_threshold))
        result[kind] = item
        print("stress", kind, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_baseline_eval.json")
    parser.add_argument("--skip-stress", action="store_true")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    result = evaluate_clean(rows, images)
    result["class_distribution"] = {"not": sum(r["label"] == 0 for r in rows), "start": sum(r["label"] == 1 for r in rows),
                                    "videos": {v: sum(r["video"] == v for r in rows) for v in sorted({r["video"] for r in rows})}}
    if not args.skip_stress:
        result["stress_frame_all_videos"] = evaluate_stress(rows, images)
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
