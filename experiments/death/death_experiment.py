"""Temporal, leakage-aware Death Detect experiments.

The original training scripts randomly split adjacent video frames.  This
module keeps chronologically contiguous train/validation/test ranges, tunes
on validation only, and evaluates robustness to capture/crop perturbations.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "death_detect" / "data"
OUT = ROOT / "experiments" / "results" / "death"
CACHE = ROOT / "experiments" / "cache" / "death"


def frame_number(path: str) -> int:
    return int(re.search(r"_(\d+)\.png$", path).group(1))


def load_rows(data=DATA):
    rows = []
    for cls, label in [("not", 0), ("death", 1)]:
        for name in os.listdir(data / cls):
            if name.endswith(".png"):
                rows.append({"frame": frame_number(name), "label": label,
                             "path": str(data / cls / name), "file": name})
    rows.sort(key=lambda r: r["frame"])
    return rows


def load_images(rows):
    return np.stack([cv2.imread(r["path"], cv2.IMREAD_COLOR) for r in rows])


def positive_groups(frames, labels, max_gap=2):
    groups = []
    for f, y in zip(frames, labels):
        if not y:
            continue
        if not groups or f - groups[-1][1] > max_gap:
            groups.append([int(f), int(f)])
        else:
            groups[-1][1] = int(f)
    return groups


def temporal_masks(frames, labels):
    """Choose split points inside positive-free gaps near 60/80%."""
    lo, hi = int(frames.min()), int(frames.max()) + 1
    span = hi - lo
    groups = positive_groups(frames, labels)
    candidates = []
    for (_, end), (next_start, _) in zip(groups, groups[1:]):
        if next_start - end >= 20:
            candidates.append((end + next_start) // 2)
    if not candidates:
        raise ValueError("positive-free split gapがありません")
    boundaries = []
    used = []
    for fraction in (.60, .80):
        target = lo + span * fraction
        available = [c for c in candidates if all(abs(c-u) > 500 for u in used)]
        boundary = min(available or candidates, key=lambda c: abs(c-target))
        boundaries.append(boundary)
        used.append(boundary)
    b1, b2 = sorted(boundaries)
    return {
        "train": frames < b1,
        "validation": (frames >= b1) & (frames < b2),
        "test": frames >= b2,
        "boundaries": [int(b1), int(b2)],
    }


def hog_features(images):
    hog = cv2.HOGDescriptor(_winSize=(64, 64), _blockSize=(16, 16),
                            _blockStride=(8, 8), _cellSize=(8, 8), _nbins=9)
    out = []
    for image in images:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        out.append(hog.compute(gray).flatten())
    return np.asarray(out, np.float32)


def raw_features(images):
    out = []
    for image in images:
        small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1))
    return np.asarray(out, np.float32)


def handcrafted_features(images):
    """Compact UI-specific measurements: white text, colored splashes and edges."""
    result = []
    for image in images:
        img = cv2.resize(image, (100, 100), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Positive notifications have bright white Japanese characters mostly in
        # the lower half and saturated team-color splashes near the top.
        white = ((hsv[:, :, 1] < 70) & (hsv[:, :, 2] > 165)).astype(np.float32)
        saturated = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 75)).astype(np.float32)
        edges = (cv2.Canny(gray, 60, 160) > 0).astype(np.float32)
        regions = []
        for arr in (white, saturated, edges):
            regions.extend([
                arr.mean(), arr[:45].mean(), arr[45:].mean(),
                arr[:, 15:85].mean(), arr[55:95, 10:90].mean(),
            ])
        # coarse spatial white-text/edgeness maps retain where the overlay text is
        for arr in (white, edges):
            small = cv2.resize(arr, (10, 10), interpolation=cv2.INTER_AREA)
            regions.extend(small.reshape(-1).tolist())
        # coarse color histogram, robust to exact hue while retaining team color context
        hist = cv2.calcHist([hsv], [0], saturated.astype(np.uint8), [12], [0, 180]).flatten()
        regions.extend((hist / max(1.0, hist.sum())).tolist())
        result.append(np.asarray(regions, np.float32))
    return np.asarray(result)


def transform_one(image, kind, rng):
    h, w = image.shape[:2]
    if kind == "clean":
        return image
    scale = 1.0
    dx = dy = 0.0
    gain = 1.0
    bias = 0.0
    jpeg = None
    blur = False
    noise = 0.0
    if kind == "shift3":
        dx, dy = rng.uniform(-3, 3, 2)
    elif kind == "shift6":
        dx, dy = rng.uniform(-6, 6, 2)
    elif kind == "scale90":
        scale = .90
    elif kind == "scale110":
        scale = 1.10
    elif kind == "dark":
        gain, bias = .72, -8.0
    elif kind == "bright":
        gain, bias = 1.18, 8.0
    elif kind == "jpeg25":
        jpeg = 25
    elif kind == "blur_noise":
        blur = True; noise = 3.0
    elif kind == "combined":
        scale = rng.uniform(.91, 1.08)
        dx, dy = rng.uniform(-5, 5, 2)
        gain = rng.uniform(.78, 1.16)
        bias = rng.uniform(-8, 8)
        jpeg = 30; noise = 1.5
    else:
        raise ValueError(kind)
    matrix = np.array([[scale, 0, (1-scale)*w/2 + dx],
                       [0, scale, (1-scale)*h/2 + dy]], np.float32)
    out = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    out = np.clip(out.astype(np.float32)*gain + bias, 0, 255).astype(np.uint8)
    if blur:
        out = cv2.GaussianBlur(out, (3, 3), .55)
    if noise:
        out = np.clip(out.astype(np.float32) + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    if jpeg is not None:
        ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        if ok:
            out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return out


def transform_images(images, kind, seed=20261216):
    rng = np.random.default_rng(seed + sum(map(ord, kind)))
    return np.stack([transform_one(image, kind, rng) for image in images])


STRESS = ["shift3", "shift6", "scale90", "scale110", "dark", "bright", "jpeg25", "blur_noise", "combined"]


def binary_metrics(y, pred, score=None):
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"precision": float(precision), "recall": float(recall), "f1": float(f1),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    if score is not None:
        out["average_precision"] = float(average_precision_score(y, score))
        out["roc_auc"] = float(roc_auc_score(y, score))
    return out


def interval_groups(frames, active, max_gap=2):
    groups = []
    for f, on in zip(frames, active):
        if not on:
            continue
        f = int(f)
        if not groups or f - groups[-1][1] > max_gap:
            groups.append([f, f])
        else:
            groups[-1][1] = f
    return groups


def overlaps(a, b, margin=1):
    return a[0] - margin <= b[1] and b[0] - margin <= a[1]


def event_metrics(frames, labels, pred):
    truth = interval_groups(frames, labels)
    predicted = interval_groups(frames, pred)
    matched_truth = [any(overlaps(t, p) for p in predicted) for t in truth]
    matched_pred = [any(overlaps(p, t) for t in truth) for p in predicted]
    delays = []
    for t, ok in zip(truth, matched_truth):
        if not ok:
            continue
        hits = [p for p in predicted if overlaps(t, p)]
        delays.append(max(0, min(p[0] for p in hits) - t[0]))
    return {
        "precision": float(np.mean(matched_pred)) if matched_pred else 0.0,
        "recall": float(np.mean(matched_truth)) if matched_truth else 0.0,
        "truth_events": len(truth), "predicted_events": len(predicted),
        "truth_detected": int(sum(matched_truth)), "predicted_correct": int(sum(matched_pred)),
        "median_detection_delay_frames": float(np.median(delays)) if delays else None,
        "mean_detection_delay_frames": float(np.mean(delays)) if delays else None,
    }


def causal_smooth(scores, frames, mode):
    if mode == "raw":
        return scores.copy()
    out = np.empty_like(scores, dtype=np.float64)
    history = []
    previous = None
    for i, (score, frame) in enumerate(zip(scores, frames)):
        if previous is None or frame - previous > 2:
            history = []
        history.append(float(score))
        previous = frame
        if mode == "ema50":
            out[i] = score if len(history) == 1 else .5*out[i-1] + .5*score
        elif mode.startswith("ma"):
            width = int(mode[2:])
            out[i] = float(np.mean(history[-width:]))
        else:
            raise ValueError(mode)
    return out


def production_detection_events(frames, scores, threshold=.9, consecutive=2, cooldown_frames=100):
    """Simulate death-counter-camera.html: fixed-interval scores, N consecutive
    high-confidence positives, then a cooldown during which inference is skipped."""
    buffer = []
    last_detection = -10**12
    detections = []
    for frame, score in zip(frames, scores):
        frame = int(frame)
        if frame - last_detection <= cooldown_frames:
            continue
        buffer.append(float(score) >= threshold)
        if len(buffer) > consecutive:
            buffer.pop(0)
        if len(buffer) == consecutive and all(buffer):
            detections.append([frame, frame])
            last_detection = frame
            buffer = []
    return detections


def state_machine_detection_events(frames, scores, threshold, enter_consecutive=2, exit_consecutive=3):
    """Edge-triggered death counter: fire once when positive evidence starts and
    re-arm only after enough consecutive negative frames."""
    active = False
    positive_run = 0
    negative_run = 0
    detections = []
    for frame, score in zip(frames, scores):
        positive = float(score) >= threshold
        if positive:
            positive_run += 1
            negative_run = 0
        else:
            negative_run += 1
            positive_run = 0
        if not active and positive_run >= enter_consecutive:
            detections.append([int(frame), int(frame)])
            active = True
        elif active and negative_run >= exit_consecutive:
            active = False
    return detections


def match_point_events(truth, detected, margin=2):
    used_truth = set()
    matched_pred = []
    assignments = []
    for pred_index, point in enumerate(detected):
        candidates = [i for i, t in enumerate(truth)
                      if i not in used_truth and overlaps(point, t, margin=margin)]
        if candidates:
            truth_index = min(candidates, key=lambda i: abs(point[0]-truth[i][0]))
            used_truth.add(truth_index)
            matched_pred.append(True)
            assignments.append((pred_index, truth_index))
        else:
            matched_pred.append(False)
    return used_truth, matched_pred, assignments


def point_event_metrics(truth, detected, settings, margin=2):
    used_truth, matched_pred, assignments = match_point_events(truth, detected, margin)
    matched_truth = [i in used_truth for i in range(len(truth))]
    delays = [max(0, detected[p][0]-truth[t][0]) for p, t in assignments]
    return {"precision": float(np.mean(matched_pred)) if matched_pred else 0.0,
            "recall": float(np.mean(matched_truth)) if matched_truth else 0.0,
            "truth_events": len(truth), "detected_events": len(detected),
            "truth_detected": int(sum(matched_truth)), "correct_detections": int(sum(matched_pred)),
            "duplicate_or_false_detections": int(len(detected)-sum(matched_pred)),
            "median_detection_delay_frames": float(np.median(delays)) if delays else None,
            "mean_detection_delay_frames": float(np.mean(delays)) if delays else None,
            "settings": settings}


def state_machine_event_metrics(frames, labels, scores, threshold, enter_consecutive=2, exit_consecutive=3):
    truth = interval_groups(frames, labels)
    detected = state_machine_detection_events(frames, scores, threshold, enter_consecutive, exit_consecutive)
    return point_event_metrics(truth, detected, {"threshold": threshold,
                                                 "enter_consecutive": enter_consecutive,
                                                 "exit_consecutive": exit_consecutive})


def production_event_metrics(frames, labels, scores, threshold=.9, consecutive=2, cooldown_frames=100):
    truth = interval_groups(frames, labels)
    detected = production_detection_events(frames, scores, threshold, consecutive, cooldown_frames)
    # Match point detections one-to-one to truth intervals.  Without this,
    # repeated triggers inside one long positive interval would all count as
    # correct and inflate precision for a death-counting application.
    used_truth = set()
    matched_pred = []
    assignments = []
    for pred_index, point in enumerate(detected):
        candidates = [i for i, t in enumerate(truth)
                      if i not in used_truth and overlaps(point, t, margin=2)]
        if candidates:
            truth_index = min(candidates, key=lambda i: abs(point[0]-truth[i][0]))
            used_truth.add(truth_index)
            matched_pred.append(True)
            assignments.append((pred_index, truth_index))
        else:
            matched_pred.append(False)
    matched_truth = [i in used_truth for i in range(len(truth))]
    delays = []
    for pred_index, truth_index in assignments:
        delays.append(max(0, detected[pred_index][0]-truth[truth_index][0]))
    return {"precision": float(np.mean(matched_pred)) if matched_pred else 0.0,
            "recall": float(np.mean(matched_truth)) if matched_truth else 0.0,
            "truth_events": len(truth), "detected_events": len(detected),
            "truth_detected": int(sum(matched_truth)), "correct_detections": int(sum(matched_pred)),
            "duplicate_or_false_detections": int(len(detected)-sum(matched_pred)),
            "median_detection_delay_frames": float(np.median(delays)) if delays else None,
            "mean_detection_delay_frames": float(np.mean(delays)) if delays else None,
            "settings": {"threshold": threshold, "consecutive": consecutive,
                         "cooldown_frames": cooldown_frames}}


def evaluate_thresholds(y, score):
    thresholds = np.unique(np.quantile(score, np.linspace(.01, .99, 399)))
    best = (None, -1.0)
    for threshold in thresholds:
        pred = score >= threshold
        _, _, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        if f1 > best[1]:
            best = (float(threshold), float(f1))
    return best


@dataclass
class FeatureModel:
    name: str
    extractor: object
    classifier: object
    scaler: object
    train_seconds: float
    inference_seconds_per_1000: float


def fit_feature_model(name, extractor, kind, images, y, masks):
    train = masks["train"]
    X = extractor(images)
    rng = np.random.default_rng(42)
    if "balanced" in kind:
        pos = np.where(train & (y == 1))[0]
        neg = np.where(train & (y == 0))[0]
        neg = rng.choice(neg, len(pos), replace=False)
        fit_indices = np.sort(np.r_[pos, neg])
        class_weight = None
    else:
        fit_indices = np.where(train)[0]
        class_weight = "balanced"
    if kind.startswith("rbf_svm"):
        classifier = SVC(C=1, gamma="scale", kernel="rbf")
    elif kind.startswith("linear_svm"):
        classifier = LinearSVC(C=.5, class_weight=class_weight, random_state=42, max_iter=10000)
    elif kind.startswith("logistic"):
        classifier = LogisticRegression(C=2, class_weight=class_weight, max_iter=2000, random_state=42)
    elif kind.startswith("sgd_logistic"):
        classifier = SGDClassifier(loss="log_loss", alpha=1e-5, class_weight=class_weight,
                                   random_state=42, max_iter=2000, tol=1e-4)
    else:
        raise ValueError(kind)
    scaler = StandardScaler()
    start = time.perf_counter()
    xfit = scaler.fit_transform(X[fit_indices])
    classifier.fit(xfit, y[fit_indices])
    train_seconds = time.perf_counter() - start
    def predict_scores(subset_images):
        z = scaler.transform(extractor(subset_images))
        if hasattr(classifier, "decision_function"):
            return classifier.decision_function(z)
        return classifier.predict_proba(z)[:, 1]
    sample = images[:256]
    predict_scores(sample[:8])
    start = time.perf_counter(); predict_scores(sample)
    infer = (time.perf_counter()-start) * 1000 / len(sample) * 1000
    return {"name": name, "kind": kind, "predict_scores": predict_scores,
            "train_seconds": train_seconds, "inference_us_per_frame": infer,
            "train_samples": len(fit_indices), "classifier": classifier, "scaler": scaler}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def run_feature_experiments(images, labels, frames, masks, quick=False):
    extractors = {
        "hog": hog_features,
        "raw": raw_features,
        "ui": handcrafted_features,
    }
    specs = [
        ("baseline_hog_rbf_svm_balanced", "hog", "rbf_svm_balanced"),
        ("hog_linear_svm_balanced", "hog", "linear_svm_balanced"),
        ("hog_logistic_balanced", "hog", "logistic_balanced"),
        ("hog_logistic_weighted_allneg", "hog", "logistic_weighted"),
        ("ui_logistic_weighted_allneg", "ui", "logistic_weighted"),
    ]
    # Raw-pixel SGD was tried initially but was disproportionately slow for no
    # methodological benefit over the existing HOG baseline; it is excluded from
    # the main comparison and recorded as a failed/abandoned variant in the report.
    result = {"feature_models": []}
    # Precompute each extractor once; model closures recompute for transformed
    # stress sets, but clean inference uses the cache inside this loop.
    for name, feature_name, kind in specs:
        print("fit", name, flush=True)
        model = fit_feature_model(name, extractors[feature_name], kind, images, labels, masks)
        validation = masks["validation"]
        score = model["predict_scores"](images[validation])
        rows = []
        for post in ["raw", "ema50", "ma2", "ma3", "ma5"]:
            smoothed = causal_smooth(score, frames[validation], post)
            default_threshold = 0.0 if not np.all((smoothed >= 0) & (smoothed <= 1)) else .5
            tuned, vf1 = evaluate_thresholds(labels[validation], smoothed)
            for policy, threshold in [("default", default_threshold), ("validation_f1", tuned)]:
                pred = smoothed >= threshold
                rows.append({"postprocess": post, "threshold_policy": policy, "threshold": float(threshold),
                             "validation_frame": binary_metrics(labels[validation], pred, smoothed),
                             "validation_event": event_metrics(frames[validation], labels[validation], pred)})
        best = max((r for r in rows if r["threshold_policy"] == "validation_f1"),
                   key=lambda r: (r["validation_frame"]["f1"], r["validation_event"]["recall"], -r["validation_frame"]["fp"]))
        result["feature_models"].append({
            "name": name, "feature": feature_name, "kind": kind,
            "train_seconds": model["train_seconds"],
            "inference_us_per_frame": model["inference_us_per_frame"],
            "train_samples": model["train_samples"],
            "validation_thresholds": rows, "selected_validation": best,
        })
        # Save predictor for the stress/final stage in-memory outside JSON.
        model["validation_score"] = score
        result.setdefault("_models", []).append(model | {"experiment": result["feature_models"][-1]})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT/"death_feature_results.json")
    args = parser.parse_args()
    rows = load_rows()
    labels = np.asarray([r["label"] for r in rows], np.int64)
    frames = np.asarray([r["frame"] for r in rows], np.int64)
    CACHE.mkdir(parents=True, exist_ok=True)
    image_cache = CACHE/"images_uint8.npy"
    if image_cache.exists():
        images = np.load(image_cache)
    else:
        images = load_images(rows)
        np.save(image_cache, images)
    masks = temporal_masks(frames, labels)
    print({k: (int(v.sum()), int(labels[v].sum()), float(labels[v].mean())) for k, v in masks.items() if k != "boundaries"}, masks["boundaries"], flush=True)
    result = run_feature_experiments(images, labels, frames, masks, args.quick)
    result.pop("_models", None)
    result["dataset"] = {"samples": len(labels), "positive": int(labels.sum()),
                         "positive_rate": float(labels.mean()), "frame_min": int(frames.min()),
                         "frame_max": int(frames.max()), "single_source_video": True}
    result["split"] = {k: {"samples": int(v.sum()), "positive": int(labels[v].sum()),
                           "positive_rate": float(labels[v].mean())}
                       for k, v in masks.items() if k != "boundaries"}
    result["split"]["boundaries"] = masks["boundaries"]
    result["stress_variants"] = STRESS
    result["notes"] = [
        "splitはpositive eventをまたがないframe間隔内の境界。validationのみで閾値/postprocessを選択。",
        "feature modelのinference時間は256枚batchのfeature抽出+予測を含むCPU時間。",
        "この結果は中間出力。最終test/stress評価は death_final_eval.py で実施する。",
    ]
    write_json(args.output, result)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
