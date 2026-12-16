"""Refine the normalized-shape operating threshold around the robust region."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.start.start_common import CACHE, OUT, load_gray_images, load_rows, transform_images, write_json
from experiments.start.start_normalized_shape_experiment import normalized_shape_features
from experiments.start.start_shape_stress_experiment import events_for_scores

CAPTURE_AUGMENT = ["shift2", "scale90", "scale110", "dark", "bright"]
THRESHOLDS = [.45, .4, .35, .3, .25, .2, .15]
STRESS_KINDS = ["bright", "combined", "shift4"]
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
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    videos = np.asarray([r["video"] for r in rows])
    x_clean = np.load(CACHE/"normalized_features_clean.npy")
    aug = {kind: np.load(CACHE/f"normalized_features_{kind}.npy") for kind in CAPTURE_AUGMENT}
    result = {"thresholds": THRESHOLDS, "directions": {}}
    for train_video, test_video in [("output", "output_2"), ("output_2", "output")]:
        train = np.where(videos == train_video)[0]; test = np.where(videos == test_video)[0]
        models = {"normalized_unaugmented": fit(x_clean[train], labels[train])}
        x_train = np.concatenate([x_clean[train]]+[aug[kind][train] for kind in CAPTURE_AUGMENT], axis=0)
        y_train = np.tile(labels[train], len(CAPTURE_AUGMENT)+1)
        models["normalized_joint_capture"] = fit(x_train, y_train)
        stress_x = {}
        for kind in STRESS_KINDS:
            stress_x[kind] = normalized_shape_features(transform_images(images[test], kind, seed=200))
        direction = {}
        for name, model in models.items():
            scores = model.predict_proba(x_clean)[:, 1]
            entry = {"clean_events": scan(rows, scores, test_video), "stress": {}}
            for kind, tx in stress_x.items():
                stress_scores = model.predict_proba(tx)[:, 1]
                full_scores = scores.copy(); full_scores[test] = stress_scores
                entry["stress"][kind] = {"events": scan(rows, full_scores, test_video),
                                          "positive_score_quantiles": np.quantile(stress_scores[labels[test] == 1], [0, .1, .5, .9, 1]).tolist(),
                                          "negative_score_quantiles": np.quantile(stress_scores[labels[test] == 0], [0, .9, .99, 1]).tolist()}
            direction[name] = entry
        result["directions"][f"{train_video}_to_{test_video}"] = direction
    out = OUT/"start_normalized_threshold_refine.json"
    write_json(out, result)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
