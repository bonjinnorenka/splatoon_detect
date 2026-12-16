"""Joint positive+negative augmentation experiments for shape Start Detect."""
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
from experiments.start.start_cross_video_experiment import shape_features
from experiments.start.start_shape_stress_experiment import events_for_scores

AUGMENT_SETS = {
    "joint_brightness": ["dark", "bright"],
    "joint_capture": ["shift2", "scale90", "scale110", "dark", "bright"],
    "joint_quality": ["jpeg30", "blur_noise", "downscale50"],
    "joint_all": ["shift2", "scale90", "scale110", "dark", "bright", "jpeg30", "blur_noise", "downscale50"],
}


def fit(x, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(x, labels)
    return model


def feature_cache(images):
    CACHE.mkdir(parents=True, exist_ok=True)
    caches = {}
    for kind in ["clean"]+AUGMENT_SETS["joint_all"]:
        path = CACHE/f"shape_features_{kind}.npy"
        if path.exists():
            caches[kind] = np.load(path)
        else:
            source = images if kind == "clean" else transform_images(images, kind, seed=500)
            start = time.time()
            caches[kind] = shape_features(source)
            np.save(path, caches[kind])
            print("cached", kind, round(time.time()-start, 2), flush=True)
    return caches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_shape_joint_augment.json")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    caches = feature_cache(images)
    x_clean = caches["clean"]
    result = {"threshold": .5, "directions": {}}
    triggers = {"edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
                "edge_enter2_exit3": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 3}}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        direction = {}
        models = {"unaugmented": fit(x_clean[train], labels[train])}
        for name, kinds in AUGMENT_SETS.items():
            xs = [x_clean[train]] + [caches[kind][train] for kind in kinds]
            x_train = np.concatenate(xs, axis=0)
            y_train = np.tile(labels[train], len(kinds)+1)
            start = time.time()
            models[name] = fit(x_train, y_train)
            print(train_video, name, "fit_seconds", round(time.time()-start, 2), flush=True)
        for name, model in models.items():
            scores = model.predict_proba(x_clean)[:, 1]
            entry = {"clean_frame": frame_metrics(labels[test], scores[test], .5),
                     "clean_events": events_for_scores(rows, scores, .5, test_video, triggers), "stress": {}}
            for kind in STRESS:
                transformed = transform_images(images[test], kind, seed=200)
                stress_scores = model.predict_proba(shape_features(transformed))[:, 1]
                full_scores = np.asarray(scores).copy()
                full_scores[test] = stress_scores
                entry["stress"][kind] = {"frame": frame_metrics(labels[test], stress_scores, .5),
                                          "events": events_for_scores(rows, full_scores, .5, test_video, triggers)}
            direction[name] = entry
            print(train_video, "->", test_video, name, entry["clean_frame"], flush=True)
        result["directions"][f"{train_video}_to_{test_video}"] = direction
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
