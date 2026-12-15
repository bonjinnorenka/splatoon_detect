"""Augmented balanced-HOG RBF-SVM experiment for Death Detect."""
from __future__ import annotations

import argparse
import joblib
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.death.death_experiment import (
    CACHE, OUT, STRESS, hog_features, load_rows, state_machine_event_metrics,
    temporal_masks, transform_images, transform_one, write_json,
)
from experiments.death.death_final_eval import score_validation, summarize_test, test_with_selection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"death_hog_augmented_rbf.json")
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    rows = load_rows(); labels = np.asarray([r["label"] for r in rows], np.int64)
    frames = np.asarray([r["frame"] for r in rows], np.int64)
    images = np.load(CACHE/"images_uint8.npy")
    masks = temporal_masks(frames, labels)
    train = masks["train"]
    rng = np.random.default_rng(42)
    pos = np.where(train & (labels == 1))[0]
    neg = rng.choice(np.where(train & (labels == 0))[0], len(pos), replace=False)
    base_indices = np.sort(np.r_[pos, neg])
    aug_rng = np.random.default_rng(args.seed)
    variants = ["shift3", "shift6", "scale90", "scale110", "dark", "bright", "jpeg25", "blur_noise", "combined"]
    augmented = [transform_one(images[i], str(aug_rng.choice(variants)), aug_rng) for i in base_indices]
    fit_images = np.concatenate([images[base_indices], np.stack(augmented)])
    fit_labels = np.concatenate([labels[base_indices], labels[base_indices]])
    started = time.perf_counter()
    features = hog_features(fit_images)
    scaler = StandardScaler(); x = scaler.fit_transform(features)
    classifier = SVC(C=1, gamma="scale", kernel="rbf")
    classifier.fit(x, fit_labels)
    train_seconds = time.perf_counter()-started

    def predict(subset):
        return classifier.decision_function(scaler.transform(hog_features(subset)))

    validation_idx = np.where(masks["validation"])[0]; test_idx = np.where(masks["test"])[0]
    validation_images = {"clean": images[validation_idx]}; test_images = {"clean": images[test_idx]}
    for kind in STRESS:
        validation_images[kind] = transform_images(images[validation_idx], kind)
        test_images[kind] = transform_images(images[test_idx], kind)
    validation_scores = {kind: predict(subset) for kind, subset in validation_images.items()}
    test_scores = {kind: predict(subset) for kind, subset in test_images.items()}
    selection, _ = score_validation(labels, frames, validation_idx, validation_scores)
    test = test_with_selection(labels, frames, test_idx, test_scores, selection)
    sm = {}
    for kind in ["clean"]+STRESS:
        sm[kind] = state_machine_event_metrics(frames[test_idx], labels[test_idx], test_scores[kind],
                                                selection["threshold"], enter_consecutive=1, exit_consecutive=3)
    result = {"model": "hog_rbf_augmented_balanced", "seed": args.seed,
              "fit_samples": len(fit_labels), "base_samples": len(base_indices),
              "train_seconds": train_seconds, "selection": selection,
              "test": test, "test_summary": summarize_test(test),
              "state_machine_test": sm,
              "support_vectors": int(len(classifier.support_vectors_))}
    write_json(args.output, result)
    np.savez_compressed(OUT/"death_hog_augmented_rbf_scores.npz",
                        validation_frames=frames[validation_idx], validation_labels=labels[validation_idx],
                        test_frames=frames[test_idx], test_labels=labels[test_idx],
                        **{"validation_"+k: v for k, v in validation_scores.items()},
                        **{"test_"+k: v for k, v in test_scores.items()})
    joblib.dump(classifier, OUT/"hog_rbf_augmented_model.pkl", compress=3)
    joblib.dump(scaler, OUT/"hog_rbf_augmented_scaler.pkl")
    write_json(OUT/"hog_rbf_augmented_params.json", {
        "threshold": selection["threshold"], "postprocess": selection["postprocess"],
        "training": "balanced positive/negative sample plus one random stress variant per selected sample",
        "event_trigger": {"type": "edge_triggered_state_machine", "enter_consecutive": 1, "exit_consecutive": 3}})
    print("wrote", args.output, result["test_summary"], flush=True)


if __name__ == "__main__":
    main()
