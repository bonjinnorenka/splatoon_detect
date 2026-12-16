"""Brightness-normalized shape feature experiments for Start Detect."""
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

from experiments.start.start_common import (
    OUT, STRESS, frame_metrics, load_gray_images, load_rows, transform_images, transform_one, write_json,
)
from experiments.start.start_shape_stress_experiment import events_for_scores


def normalized_shape_features(images):
    """Shape features based on positive contrast above the per-image median.

    Unlike the hard bright-pixel threshold, positive-contrast profiles remain usable
    when the whole capture is darker or brighter. The layout is intentionally close
    to shape_features: 6 global values plus 20 row and 20 column profiles.
    """
    small = np.stack([cv2.resize(np.asarray(image), (32, 32), interpolation=cv2.INTER_LINEAR)
                      for image in images]).astype(np.float32)
    rows = []
    for image in small:
        median = float(np.median(image))
        high = float(np.quantile(image, .95))
        scale = max(high-median, 10.0)
        excess = np.clip((image-median)/scale, 0.0, 1.0)
        center = excess[6:26, 6:26]
        row_profile = center.mean(axis=1)
        col_profile = center.mean(axis=0)
        gx = image[1:-1, :-2]-image[1:-1, 2:]
        gy = image[:-2, 1:-1]-image[2:, 1:-1]
        gradient = np.sqrt(gx*gx+gy*gy)
        edge_energy = float(np.mean(np.clip(gradient/100.0, 0, 1)))
        rows.append(np.r_[image.mean()/255.0, image.std()/255.0, median/255.0, scale/255.0,
                          center.mean(), edge_energy, row_profile, col_profile])
    return np.asarray(rows, dtype=np.float32)


def contrast_shape_features(images):
    """Multiplicative brightness-invariant variant of normalized_shape_features.

    Global values are ratios, and edge energy is normalized by the image contrast
    scale, so a uniform darkening of the capture does not compress every feature.
    """
    small = np.stack([cv2.resize(np.asarray(image), (32, 32), interpolation=cv2.INTER_LINEAR)
                      for image in images]).astype(np.float32)
    rows = []
    for image in small:
        median = float(np.median(image))
        high = float(np.quantile(image, .95))
        scale = max(high-median, 10.0)
        excess = np.clip((image-median)/scale, 0.0, 1.0)
        center = excess[6:26, 6:26]
        row_profile = center.mean(axis=1)
        col_profile = center.mean(axis=0)
        gx = image[1:-1, :-2]-image[1:-1, 2:]
        gy = image[:-2, 1:-1]-image[2:, 1:-1]
        gradient = np.sqrt(gx*gx+gy*gy)
        edge_energy = float(np.mean(np.clip(gradient/(2.0*scale), 0, 1)))
        denominator = median+scale+1e-6
        rows.append(np.r_[image.mean()/denominator, image.std()/(scale+1e-6), median/denominator,
                          scale/(image.mean()+1e-6), center.mean(), edge_energy,
                          row_profile, col_profile])
    return np.asarray(rows, dtype=np.float32)


def fit(x, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(x, labels)
    return model


def fit_joint(indices, labels, images, kinds):
    rng = np.random.default_rng(42)
    fit_images = [np.asarray(images[i]) for i in indices]
    for kind in kinds:
        fit_images.extend(transform_one(np.asarray(images[i]), kind, rng) for i in indices)
    x = normalized_shape_features(np.asarray(fit_images, dtype=np.uint8))
    y = np.tile(labels, len(kinds)+1)
    return fit(x, y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"start_normalized_shape.json")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    x_all = normalized_shape_features(images)
    result = {"threshold": .5, "directions": {}}
    triggers = {"edge_enter2_exit2": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 2},
                "edge_enter2_exit3": {"type": "edge", "enter_consecutive": 2, "exit_consecutive": 3}}
    augment_sets = {
        "joint_capture": ["shift2", "scale90", "scale110", "dark", "bright"],
        "joint_all": ["shift2", "scale90", "scale110", "dark", "bright", "jpeg30", "blur_noise", "downscale50"],
    }
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        models = {"normalized_unaugmented": fit(x_all[train], labels[train])}
        for name, kinds in augment_sets.items():
            start = time.time()
            models[name] = fit_joint(train, labels[train], images, kinds)
            print(train_video, name, "fit_seconds", round(time.time()-start, 2), flush=True)
        direction = {}
        for name, model in models.items():
            scores = model.predict_proba(x_all)[:, 1]
            entry = {"clean_frame": frame_metrics(labels[test], scores[test], .5),
                     "clean_events": events_for_scores(rows, scores, .5, test_video, triggers), "stress": {}}
            for kind in STRESS:
                transformed = transform_images(images[test], kind, seed=200)
                stress_scores = model.predict_proba(normalized_shape_features(transformed))[:, 1]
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
