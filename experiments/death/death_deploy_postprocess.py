"""Deployment-oriented Death Detect evaluation for the selected HOG+RBF model.

Besides frame/event metrics, this compares browser-like trigger logic
(consecutive high-confidence frames plus cooldown) using one-to-one event
matching.  Frame units are dataset sample indices; conversion to seconds depends
on the source capture interval, so cooldown results are diagnostic rather than
an exact reproduction of the original video timing.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.death.death_experiment import (
    CACHE, OUT, STRESS, evaluate_thresholds, fit_feature_model, hog_features,
    load_rows, production_event_metrics, temporal_masks, transform_images, write_json,
)
from experiments.death.death_final_eval import score_validation, summarize_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"death_deploy_postprocess.json")
    args = parser.parse_args()
    rows = load_rows(); labels = np.asarray([r["label"] for r in rows], np.int64)
    frames = np.asarray([r["frame"] for r in rows], np.int64)
    images = np.load(CACHE/"images_uint8.npy")
    masks = temporal_masks(frames, labels)
    validation_idx = np.where(masks["validation"])[0]; test_idx = np.where(masks["test"])[0]
    model = fit_feature_model("baseline_hog_rbf_svm_balanced", hog_features, "rbf_svm_balanced",
                              images, labels, masks)
    validation_images = {"clean": images[validation_idx]}
    test_images = {"clean": images[test_idx]}
    for kind in STRESS:
        validation_images[kind] = transform_images(images[validation_idx], kind)
        test_images[kind] = transform_images(images[test_idx], kind)
    validation_scores = {kind: model["predict_scores"](subset) for kind, subset in validation_images.items()}
    test_scores = {kind: model["predict_scores"](subset) for kind, subset in test_images.items()}
    selection, all_rows = score_validation(labels, frames, validation_idx, validation_scores)
    threshold = selection["threshold"]
    variants = []
    kinds = ["clean"]+STRESS
    for consecutive, cooldown in [(1, 0), (1, 30), (2, 0), (2, 10), (2, 30), (2, 100), (3, 0), (3, 30), (3, 100)]:
        by_kind = {}
        f1s = []
        for kind in kinds:
            metric = production_event_metrics(frames[validation_idx], labels[validation_idx], validation_scores[kind],
                                              threshold=threshold, consecutive=consecutive, cooldown_frames=cooldown)
            by_kind[kind] = metric
            p, r = metric["precision"], metric["recall"]
            f1s.append(0. if p+r == 0 else 2*p*r/(p+r))
        variants.append({"consecutive": consecutive, "cooldown_frames": cooldown,
                         "mean_event_f1": float(np.mean(f1s)), "worst_event_f1": float(np.min(f1s)),
                         "mean_precision": float(np.mean([by_kind[k]["precision"] for k in kinds])),
                         "mean_recall": float(np.mean([by_kind[k]["recall"] for k in kinds])),
                         "by_kind": by_kind})
    best = max(variants, key=lambda r: (r["mean_event_f1"], r["worst_event_f1"], r["mean_precision"]+r["mean_recall"]))
    test_variants = []
    for consecutive, cooldown in [(1, 0), (2, 0), (2, 30), (2, 100), (3, 100),
                                  (best["consecutive"], best["cooldown_frames"])]:
        if any(v["consecutive"] == consecutive and v["cooldown_frames"] == cooldown for v in test_variants):
            continue
        by_kind = {}
        f1s = []
        for kind in kinds:
            metric = production_event_metrics(frames[test_idx], labels[test_idx], test_scores[kind],
                                              threshold=threshold, consecutive=consecutive, cooldown_frames=cooldown)
            by_kind[kind] = metric
            p, r = metric["precision"], metric["recall"]
            f1s.append(0. if p+r == 0 else 2*p*r/(p+r))
        test_variants.append({"consecutive": consecutive, "cooldown_frames": cooldown,
                              "mean_event_f1": float(np.mean(f1s)), "worst_event_f1": float(np.min(f1s)),
                              "mean_precision": float(np.mean([by_kind[k]["precision"] for k in kinds])),
                              "mean_recall": float(np.mean([by_kind[k]["recall"] for k in kinds])),
                              "by_kind": by_kind})
    test_result = {}
    for kind in kinds:
        from experiments.death.death_experiment import binary_metrics, event_metrics, causal_smooth
        score = causal_smooth(test_scores[kind], frames[test_idx], selection["postprocess"])
        pred = score >= threshold
        test_result[kind] = {"frame": binary_metrics(labels[test_idx], pred, score),
                             "event": event_metrics(frames[test_idx], labels[test_idx], pred)}
    result = {"model": "baseline_hog_rbf_svm_balanced",
              "timing_note": "cooldown_frames are dataset sample indices, not proven wall-clock units",
              "selection": selection, "validation_production_variants": variants,
              "validation_selected_production": best, "test_production_variants": test_variants,
              "test": test_result, "test_summary": summarize_test(test_result),
              "train_seconds": model["train_seconds"],
              "inference_us_per_frame_under_parallel_load": model["inference_us_per_frame"]}
    write_json(args.output, result)
    np.savez_compressed(OUT/"death_hog_rbf_scores.npz",
                        validation_frames=frames[validation_idx], validation_labels=labels[validation_idx],
                        test_frames=frames[test_idx], test_labels=labels[test_idx],
                        **{"validation_"+k: v for k, v in validation_scores.items()},
                        **{"test_"+k: v for k, v in test_scores.items()})
    joblib.dump(model["classifier"], OUT/"hog_rbf_temporal_model.pkl", compress=3)
    joblib.dump(model["scaler"], OUT/"hog_rbf_temporal_scaler.pkl")
    write_json(OUT/"hog_rbf_temporal_params.json", {"threshold": threshold, "postprocess": selection["postprocess"],
                                                    "event_trigger": {"type": "edge_triggered_state_machine",
                                                                      "enter_consecutive": 1,
                                                                      "exit_consecutive": 3,
                                                                      "note": "validation did not materially distinguish exit>=2; 3 frames is a practical debounce/re-arm compromise"}})
    print("wrote", args.output, "selected", best["consecutive"], best["cooldown_frames"], flush=True)


if __name__ == "__main__":
    main()
