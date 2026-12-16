"""Alignment and randomized-composite augmentation experiments."""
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.start.start_common import CACHE, OUT, load_gray_images, load_rows, transform_images, write_json
from experiments.start.start_normalized_shape_experiment import normalized_shape_features
from experiments.start.start_shape_stress_experiment import events_for_scores

THRESHOLDS = [.45, .4, .35, .3, .25, .2]
STRESS_KINDS = ["bright", "combined", "shift4"]
TRIGGERS = {"edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
            "edge_enter2_exit3": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 3}}
CAPTURE_AUGMENT = ["shift2", "scale90", "scale110", "dark", "bright"]


def combined_random_one(image, rng):
    dx = int(rng.integers(-3, 4)); dy = int(rng.integers(-3, 4))
    darken = float(rng.uniform(.78, .9))
    noise_std = float(rng.uniform(2.0, 4.0))
    sigma = float(rng.uniform(.45, .75))
    out = image.astype(np.float32)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(out, m, (100, 100), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.GaussianBlur(out*darken, (3, 3), sigma)+rng.normal(0, noise_std, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def combined_random_images(images, seed=500):
    rng = np.random.default_rng(seed)
    return np.stack([combined_random_one(np.asarray(image), rng) for image in images])


def fit(x, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(x, labels)
    return model


def cache_feature(images, kind):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE/f"normalized_features_{kind}_trainseed.npy"
    if path.exists():
        return np.load(path)
    if kind == "shift4":
        source = transform_images(images, "shift4", seed=500)
    elif kind == "combined_random":
        source = combined_random_images(images, seed=500)
    else:
        raise ValueError(kind)
    start = time.time(); x = normalized_shape_features(source); np.save(path, x)
    print("cached", kind, round(time.time()-start, 2), flush=True)
    return x


def scan(rows, scores, test_video):
    return {str(th): {name: value["strict"] for name, value in events_for_scores(rows, scores, th, test_video, TRIGGERS).items()}
            for th in THRESHOLDS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_shift_composite.json")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    x_clean = np.load(CACHE/"normalized_features_clean.npy")
    train_cache = {kind: np.load(CACHE/f"normalized_features_{kind}.npy") for kind in CAPTURE_AUGMENT}
    train_cache["shift4"] = cache_feature(images, "shift4")
    train_cache["combined_random"] = cache_feature(images, "combined_random")
    augment_sets = {
        "joint_capture": CAPTURE_AUGMENT,
        "joint_capture_shift4": CAPTURE_AUGMENT+["shift4"],
        "joint_capture_shift4_combinedrandom": CAPTURE_AUGMENT+["shift4", "combined_random"],
    }
    result = {"thresholds": THRESHOLDS, "directions": {}}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        models = {"unaugmented": fit(x_clean[train], labels[train])}
        for name, kinds in augment_sets.items():
            x_train = np.concatenate([x_clean[train]]+[train_cache[kind][train] for kind in kinds], axis=0)
            y_train = np.tile(labels[train], len(kinds)+1)
            models[name] = fit(x_train, y_train)
        stress_x = {kind: normalized_shape_features(transform_images(images[test], kind, seed=200)) for kind in STRESS_KINDS}
        direction = {}
        for name, model in models.items():
            scores = model.predict_proba(x_clean)[:, 1]
            entry = {"clean_events": scan(rows, scores, test_video), "stress": {}}
            for kind, tx in stress_x.items():
                stress_scores = model.predict_proba(tx)[:, 1]
                full_scores = scores.copy(); full_scores[test] = stress_scores
                entry["stress"][kind] = {"events": scan(rows, full_scores, test_video)}
            direction[name] = entry
            print(train_video, "->", test_video, name, flush=True)
        result["directions"][f"{train_video}_to_{test_video}"] = direction
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
