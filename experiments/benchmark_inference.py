"""Idle-condition CPU inference benchmark for representative experiment models."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.death.death_experiment import CACHE, OUT, hog_features, load_rows, write_json
from experiments.death.death_final_eval import DeathCNN, cnn_arrays
from experiments.weapon.weapon_experiments import VariantCNN, clean_arrays
from experiments.weapon.weapon_session_experiment import load_variant
from weapon_cnn.data import verify


def time_calls(fn, repeats=30):
    times = []
    for _ in range(repeats):
        tick = time.perf_counter(); fn(); times.append((time.perf_counter()-tick)*1e6)
    return {"median_us": float(np.median(times)), "p95_us": float(np.percentile(times, 95)), "repeats": repeats}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weapon-dataset", type=Path, default=Path("weapon_cnn/data/dataset_20261216"))
    parser.add_argument("--weapon-checkpoint", type=Path, default=Path("weapon_cnn/data/session_base_20261216/best.pt"))
    parser.add_argument("--output", type=Path, default=OUT/"inference_benchmark.json")
    args = parser.parse_args()
    rows = load_rows()
    images = np.load(CACHE/"images_uint8.npy")
    result = {"note": "single-process idle benchmark; batch1 is the closest browser-like death-detection setting",
              "death": {}, "weapon": {}}
    one = images[:1]
    batch = images[:256]
    clf = joblib.load(OUT/"hog_rbf_temporal_model.pkl")
    scaler = joblib.load(OUT/"hog_rbf_temporal_scaler.pkl")
    def hog_predict(x):
        return clf.decision_function(scaler.transform(hog_features(x)))
    hog_predict(batch[:8])
    result["death"]["hog_rbf_batch1_us_per_frame"] = time_calls(lambda: hog_predict(one), 60)
    r = time_calls(lambda: hog_predict(batch), 12)
    result["death"]["hog_rbf_batch256_us_per_frame"] = {k: v/256 if k.endswith("_us") else v for k, v in r.items()}
    aug_model_path = OUT/"hog_rbf_augmented_model.pkl"
    if aug_model_path.exists():
        aug_clf = joblib.load(aug_model_path)
        aug_scaler = joblib.load(OUT/"hog_rbf_augmented_scaler.pkl")
        def aug_hog_predict(x):
            return aug_clf.decision_function(aug_scaler.transform(hog_features(x)))
        aug_hog_predict(batch[:8])
        result["death"]["hog_rbf_augmented_batch1_us_per_frame"] = time_calls(lambda: aug_hog_predict(one), 60)
        r = time_calls(lambda: aug_hog_predict(batch), 12)
        result["death"]["hog_rbf_augmented_batch256_us_per_frame"] = {k: v/256 if k.endswith("_us") else v for k, v in r.items()}
    raw_model = joblib.load(Path("death_detect/death_detection_model.pkl"))
    raw_scaler = joblib.load(Path("death_detect/death_detection_scaler.pkl"))
    def raw_features(x):
        return np.asarray([cv2.cvtColor(cv2.resize(im, (64, 64), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).reshape(-1)
                           for im in x], np.float32)
    def raw_predict(x):
        return raw_model.predict_proba(raw_scaler.transform(raw_features(x)))
    raw_predict(batch[:8])
    result["death"]["raw_logistic_batch1_us_per_frame"] = time_calls(lambda: raw_predict(one), 60)
    r = time_calls(lambda: raw_predict(batch), 12)
    result["death"]["raw_logistic_batch256_us_per_frame"] = {k: v/256 if k.endswith("_us") else v for k, v in r.items()}
    torch.set_num_threads(4)
    death_cnn = DeathCNN().eval()
    def death_cnn_predict(x):
        with torch.inference_mode():
            return death_cnn(cnn_arrays(x).float()/255)
    death_cnn_predict(one); death_cnn_predict(images[:64])
    result["death"]["cnn_end_to_end_batch1_us_per_frame_torch4"] = time_calls(lambda: death_cnn_predict(one), 60)
    r = time_calls(lambda: death_cnn_predict(images[:64]), 20)
    result["death"]["cnn_end_to_end_batch64_us_per_frame_torch4"] = {k: v/64 if k.endswith("_us") else v for k, v in r.items()}
    x1 = cnn_arrays(one).float()/255
    x64 = cnn_arrays(images[:64]).float()/255
    with torch.inference_mode():
        for _ in range(5): death_cnn(x1); death_cnn(x64)
        result["death"]["cnn_inference_only_batch1_us_per_frame_torch4"] = time_calls(lambda: death_cnn(x1), 60)
        r = time_calls(lambda: death_cnn(x64), 20)
        result["death"]["cnn_inference_only_batch64_us_per_frame_torch4"] = {k: v/64 if k.endswith("_us") else v for k, v in r.items()}
    if args.weapon_checkpoint.exists():
        model, checkpoint = load_variant(args.weapon_checkpoint)
        _, weapon_rows = verify(args.weapon_dataset)
        x, _ = clean_arrays(args.weapon_dataset, weapon_rows[:40], checkpoint["classes"], checkpoint["height"], checkpoint["width"])
        x = x.float()/255
        with torch.inference_mode():
            for _ in range(5): model(x[:8]); model(x)
            result["weapon"]["cnn_inference_batch1_us_per_crop_torch4"] = time_calls(lambda: model(x[:1]), 60)
            r = time_calls(lambda: model(x[:8]), 30)
            result["weapon"]["cnn_inference_batch8_us_per_crop_torch4"] = {k: v/8 if k.endswith("_us") else v for k, v in r.items()}
            r = time_calls(lambda: model(x), 20)
            result["weapon"]["cnn_inference_batch40_us_per_crop_torch4"] = {k: v/40 if k.endswith("_us") else v for k, v in r.items()}
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
