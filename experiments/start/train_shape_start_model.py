"""Train the deployable shape-feature logistic Start Detect model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.start.start_common import load_gray_images, load_rows
from experiments.start.start_cross_video_experiment import shape_features
from experiments.start.start_normalized_shape_experiment import contrast_shape_features, normalized_shape_features
from experiments.start.start_shape_stress_experiment import fit_augmented_shape
from experiments.start.start_common import transform_images, transform_one
from experiments.start.start_shift_composite_experiment import combined_random_images

FEATURE_NAMES = {
    "binary": (["mean", "std", "dark_ratio", "bright_ratio", "center_bright_ratio", "edge_density"] +
               [f"row_bright_{i}" for i in range(20)] + [f"col_bright_{i}" for i in range(20)]),
    "normalized": (["mean", "std", "median", "contrast_scale", "center_excess", "edge_energy"] +
                   [f"row_excess_{i}" for i in range(20)] + [f"col_excess_{i}" for i in range(20)]),
    "contrast": (["mean_ratio", "std_ratio", "median_ratio", "scale_mean_ratio", "center_excess", "edge_energy"] +
                 [f"row_excess_{i}" for i in range(20)] + [f"col_excess_{i}" for i in range(20)]),
}


def feature_function(feature_type):
    return {"binary": shape_features, "normalized": normalized_shape_features, "contrast": contrast_shape_features}[feature_type]


def fit_joint_capture(indices, labels, images, feature_fn, variants):
    fit_images = [np.asarray(images[i]) for i in indices]
    for variant in variants:
        if variant == "combined_random":
            fit_images.extend(combined_random_images(images[indices], seed=500))
        else:
            fit_images.extend(transform_images(images[indices], variant, seed=500))
    x = feature_fn(np.asarray(fit_images, dtype=np.uint8))
    y = np.tile(labels, len(variants)+1)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
    model.fit(x, y)
    return model


def export_json(model, path, threshold, positive_augmentation, feature_type, augmentation_variants):
    scaler = model.named_steps["standardscaler"]
    logistic = model.named_steps["logisticregression"]
    payload = {
        "model_type": "shape_logistic_start",
        "feature_type": feature_type,
        "image_size": 32,
        "feature_names": FEATURE_NAMES[feature_type],
        "weights": logistic.coef_[0].astype(float).tolist(),
        "bias": float(logistic.intercept_[0]),
        "scaler": {"means": scaler.mean_.astype(float).tolist(), "stds": scaler.scale_.astype(float).tolist()},
        "recommended_probability_threshold": float(threshold),
        "training": {
            "input": "100x100 grayscale start ROI crops resized to 32x32",
            "class_weight": "balanced",
            "positive_augmentation": bool(positive_augmentation),
            "joint_capture_augmentation": bool(augmentation_variants),
            "augmentation_variants": list(augmentation_variants),
            "feature_edge_density": "interior gradient count / 900",
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-json", type=Path, default=ROOT/"start_detect"/"shape_logistic_model.json")
    parser.add_argument("--model-pkl", type=Path, default=ROOT/"start_detect"/"shape_logistic_model.pkl")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--positive-augmentation", action="store_true")
    parser.add_argument("--joint-capture", action="store_true")
    parser.add_argument("--include-shift4", action="store_true")
    parser.add_argument("--include-composite-random", action="store_true")
    parser.add_argument("--feature-type", choices=["binary", "normalized", "contrast"], default="binary")
    args = parser.parse_args()
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows], dtype=np.int32)
    indices = np.arange(len(rows))
    feature_fn = feature_function(args.feature_type)
    if args.joint_capture or args.include_shift4 or args.include_composite_random:
        variants = ["shift2", "scale90", "scale110", "dark", "bright"]
        if args.include_shift4:
            variants.append("shift4")
        if args.include_composite_random:
            variants.append("combined_random")
        model = fit_joint_capture(indices, labels, images, feature_fn, variants)
        augmentation_variants = variants
    elif args.positive_augmentation:
        if args.feature_type != "binary":
            raise ValueError("positive-only augmentation is implemented in fit_augmented_shape only for binary features")
        model = fit_augmented_shape(indices, labels, images)
        augmentation_variants = ["shift2", "shift4", "scale90", "scale110", "dark", "bright", "jpeg30", "downscale50"]
    else:
        augmentation_variants = []
        x = feature_fn(images)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42))
        model.fit(x, labels)
    export_json(model, args.model_json, args.threshold, args.positive_augmentation, args.feature_type, augmentation_variants)
    joblib.dump({"model": model, "threshold": args.threshold, "feature_names": FEATURE_NAMES[args.feature_type]}, args.model_pkl, compress=3)
    print("wrote", args.model_json, args.model_pkl, flush=True)


if __name__ == "__main__":
    main()
