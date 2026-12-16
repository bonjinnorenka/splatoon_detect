"""Export the validated Death HOG+RBF-SVM artifacts to static browser files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def write_browser_model(classifier_path, scaler_path, params_path, output_json):
    classifier = joblib.load(classifier_path)
    scaler = joblib.load(scaler_path)
    params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    support_vectors = np.asarray(classifier.support_vectors_, dtype="<f4")
    dual_coefficients = np.asarray(classifier.dual_coef_[0], dtype="<f4")
    means = np.asarray(scaler.mean_, dtype="<f4")
    stds = np.asarray(scaler.scale_, dtype="<f4")
    if support_vectors.shape[1] != len(means) or len(dual_coefficients) != len(support_vectors):
        raise ValueError("model/scaler dimensions do not match")
    output_json = Path(output_json)
    output_bin = output_json.with_suffix(".bin")
    with output_bin.open("wb") as stream:
        for array in (support_vectors, dual_coefficients, means, stds):
            stream.write(array.tobytes(order="C"))
    payload = {
        "model_type": "death_hog_rbf_svm",
        "feature_type": "opencv_hog",
        "image_size": 64,
        "hog_config": {
            "win_size": [64, 64], "block_size": [16, 16], "block_stride": [8, 8],
            "cell_size": [8, 8], "nbins": 9, "gamma_correction": True,
            "win_sigma": 4.0, "l2hys_threshold": 0.2,
        },
        "feature_count": int(support_vectors.shape[1]),
        "support_vector_count": int(support_vectors.shape[0]),
        "gamma": float(classifier._gamma),
        "intercept": float(classifier.intercept_[0]),
        "threshold": float(params["threshold"]),
        "event_trigger": params["event_trigger"],
        "binary_file": output_bin.name,
        "binary_format": {
            "dtype": "float32-le",
            "order": ["support_vectors", "dual_coefficients", "scaler_means", "scaler_stds"],
            "support_vectors_shape": [int(support_vectors.shape[0]), int(support_vectors.shape[1])],
        },
        "training": params.get("training"),
    }
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return output_json, output_bin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("classifier", type=Path)
    parser.add_argument("scaler", type=Path)
    parser.add_argument("params", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("hog_rbf_death_model.json"))
    args = parser.parse_args()
    print(write_browser_model(args.classifier, args.scaler, args.params, args.output))


if __name__ == "__main__":
    main()
