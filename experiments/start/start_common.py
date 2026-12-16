"""Shared Start Detect dataset, stress, and event-eval utilities."""
from __future__ import annotations

import json
import re
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"start_detect"/"data"
CACHE = ROOT/"experiments"/"cache"/"start"
OUT = ROOT/"experiments"/"results"/"start"
sys.path.insert(0, str(ROOT/"start_detect"))

SAMPLE_SECONDS = 0.5
STRESS = ["shift2", "shift4", "scale90", "scale110", "dark", "bright", "jpeg30", "blur_noise", "downscale50", "combined"]


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def load_rows():
    rows = []
    for class_name, label in [("not", 0), ("start", 1)]:
        for path in sorted((DATA/class_name).glob("*.png")):
            match = re.fullmatch(r"output(?:_(2))?_(\d+)", path.stem)
            if not match:
                raise ValueError(f"unexpected filename: {path.name}")
            rows.append({"path": path, "label": label, "video": "output_2" if match.group(1) else "output",
                         "frame": int(match.group(2))})
    rows.sort(key=lambda r: (r["video"], r["frame"], r["label"]))
    for i, row in enumerate(rows):
        row["index"] = i
    return rows


def load_gray_images(rows):
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE/"gray100.npy"
    index_cache = CACHE/"image_index.json"
    key = [[str(r["path"]), r["label"], r["video"], r["frame"]] for r in rows]
    if cache.exists() and index_cache.exists() and json.loads(index_cache.read_text()) == key:
        return np.load(cache, mmap_mode="r")
    images = np.empty((len(rows), 100, 100), dtype=np.uint8)
    for i, row in enumerate(rows):
        image = cv2.imread(str(row["path"]), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"cannot read {row['path']}")
        if image.shape != (100, 100):
            image = cv2.resize(image, (100, 100), interpolation=cv2.INTER_LINEAR)
        images[i] = image
    np.save(cache, images)
    index_cache.write_text(json.dumps(key), encoding="utf-8")
    return np.load(cache, mmap_mode="r")


def positive_events(rows, video=None):
    selected = sorted((r for r in rows if r["label"] == 1 and (video is None or r["video"] == video)),
                      key=lambda r: (r["video"], r["frame"]))
    events = []
    for row in selected:
        if not events or row["video"] != events[-1]["video"] or row["frame"] > events[-1]["end"]+1:
            events.append({"video": row["video"], "start": row["frame"], "end": row["frame"], "frames": []})
        events[-1]["end"] = row["frame"]
        events[-1]["frames"].append(row["frame"])
    for i, event in enumerate(events):
        event["event_id"] = i
        event["length"] = event["end"]-event["start"]+1
    return events


def frame_metrics(labels, scores, threshold):
    labels = np.asarray(labels); scores = np.asarray(scores)
    pred = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(labels, pred, labels=[0, 1], zero_division=0)
    return {"accuracy": float(accuracy_score(labels, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
            "precision": float(precision[1]), "recall": float(recall[1]), "f1": float(f1[1]),
            "average_precision": float(average_precision_score(labels, scores)),
            "fp": int(np.sum(pred & (labels == 0))), "fn": int(np.sum((~pred) & (labels == 1))),
            "tp": int(np.sum(pred & (labels == 1))), "tn": int(np.sum((~pred) & (labels == 0)))}


def production_detection_events(frames, positive, consecutive=2, cooldown_frames=240):
    """Approximate camera-app.html at 0.5s/sample: ten 100ms positives ~= two
    consecutive dataset samples, and 120s cooldown ~= 240 dataset frames."""
    buffer = deque(maxlen=consecutive)
    last_detection = -10**9
    detections = []
    for frame, is_positive in zip(frames, positive):
        if frame-last_detection <= cooldown_frames:
            continue
        buffer.append(1 if is_positive else 0)
        if len(buffer) == consecutive and all(buffer):
            detections.append(int(frame))
            last_detection = int(frame)
            buffer.clear()
    return detections


def edge_detection_events(frames, positive, enter_consecutive=1, exit_consecutive=2):
    active = False; positive_run = 0; negative_run = 0; detections = []
    for frame, is_positive in zip(frames, positive):
        if is_positive:
            positive_run += 1; negative_run = 0
        else:
            negative_run += 1; positive_run = 0
        if not active and positive_run >= enter_consecutive:
            detections.append(int(frame)); active = True
        elif active and negative_run >= exit_consecutive:
            active = False
    return detections


def match_events(detections, truth_events, tolerance_frames=1):
    remaining = [dict(e) for e in truth_events]
    matched_pairs = []; false_positive_frames = []; duplicate_frames = []
    matched_truth_ids = set()
    for detection in sorted(detections):
        hit = None
        duplicate = False
        for event in truth_events:
            if event["start"]-tolerance_frames <= detection <= event["end"]+tolerance_frames:
                hit = event
                duplicate = event["event_id"] in matched_truth_ids
                break
        if hit is None:
            false_positive_frames.append(int(detection))
        elif duplicate:
            duplicate_frames.append(int(detection))
        else:
            matched_truth_ids.add(hit["event_id"])
            matched_pairs.append({"detection": int(detection), "truth_start": int(hit["start"]),
                                  "truth_end": int(hit["end"]), "delay_frames": int(detection-hit["start"])})
    matched_ids = {p["truth_start"] for p in matched_pairs}
    missed = [e for e in truth_events if e["start"] not in matched_ids]
    delays = [p["delay_frames"] for p in matched_pairs]
    detected_count = len(detections)
    matched_count = len(matched_pairs)
    return {"detections": int(detected_count), "truth_events": len(truth_events),
            "matched": int(matched_count), "false_positive_events": len(false_positive_frames),
            "missed_events": len(missed), "duplicate_events": len(duplicate_frames),
            "precision": matched_count/detected_count if detected_count else 0.0,
            "recall": matched_count/len(truth_events) if truth_events else 0.0,
            "f1": (2*matched_count/(detected_count+len(truth_events)) if detected_count+len(truth_events) else 0.0),
            "mean_delay_frames": float(np.mean(delays)) if delays else None,
            "median_delay_frames": float(np.median(delays)) if delays else None,
            "max_delay_frames": int(max(delays)) if delays else None,
            "mean_delay_seconds": float(np.mean(delays)*SAMPLE_SECONDS) if delays else None,
            "matches": matched_pairs, "false_positive_frames": false_positive_frames,
            "duplicate_frames": duplicate_frames, "missed": missed}


def timeline_indices(rows, video):
    subset = sorted([r for r in rows if r["video"] == video], key=lambda r: r["frame"])
    by_frame = {r["frame"]: i for i, r in enumerate(subset)}
    first, last = subset[0]["frame"], subset[-1]["frame"]
    frames = np.arange(first, last+1, dtype=np.int32)
    observed_pos = np.array([r["frame"] for r in subset], dtype=np.int32)
    insert = np.searchsorted(observed_pos, frames)
    exact = (insert < len(observed_pos)) & (observed_pos[np.clip(insert, 0, len(observed_pos)-1)] == frames)
    previous = insert-1
    next_ = insert
    previous_valid = previous >= 0
    next_valid = next_ < len(observed_pos)
    previous_distance = np.where(previous_valid, frames-observed_pos[np.clip(previous, 0, len(observed_pos)-1)], 10**9)
    next_distance = np.where(next_valid, observed_pos[np.clip(next_, 0, len(observed_pos)-1)]-frames, 10**9)
    # Missing files are almost always deduplicated negatives. On ties prefer the
    # next observed row so a positive frame never contaminates the following gap.
    positions = np.where(exact, np.clip(insert, 0, len(observed_pos)-1),
                         np.where(next_distance <= previous_distance, np.clip(next_, 0, len(observed_pos)-1),
                                  np.clip(previous, 0, len(observed_pos)-1)))
    row_indices = np.array([r["index"] for r in subset], dtype=np.int32)
    return frames, row_indices[positions], by_frame


def evaluate_event_sequence(frames, labels, scores, threshold, truth_events, trigger, tolerance_frames=1):
    positive = np.asarray(scores) >= threshold
    if trigger["type"] == "production":
        detections = production_detection_events(frames, positive, trigger.get("consecutive", 2), trigger.get("cooldown_frames", 240))
    elif trigger["type"] == "edge":
        detections = edge_detection_events(frames, positive, trigger.get("enter_consecutive", 1), trigger.get("exit_consecutive", 2))
    else:
        raise ValueError(trigger)
    result = match_events(detections, truth_events, tolerance_frames)
    result["trigger"] = dict(trigger); result["threshold"] = float(threshold)
    return result


def transform_one(image, kind, rng=None):
    rng = rng or np.random.default_rng(0)
    out = image.astype(np.float32)
    if kind.startswith("shift"):
        amount = int(kind[5:])
        dx = int(rng.integers(-amount, amount+1)); dy = int(rng.integers(-amount, amount+1))
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        out = cv2.warpAffine(out, m, (100, 100), borderMode=cv2.BORDER_REPLICATE)
    elif kind == "scale90":
        small = cv2.resize(out, (90, 90), interpolation=cv2.INTER_LINEAR)
        out = cv2.copyMakeBorder(small, 5, 5, 5, 5, cv2.BORDER_REPLICATE)
    elif kind == "scale110":
        large = cv2.resize(out, (110, 110), interpolation=cv2.INTER_LINEAR)
        out = large[5:105, 5:105]
    elif kind == "dark":
        out = out*.72
    elif kind == "bright":
        out = np.minimum(255, out*1.28+8)
    elif kind == "jpeg30":
        encoded = cv2.imencode(".jpg", out.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 30])[1]
        out = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    elif kind == "blur_noise":
        out = cv2.GaussianBlur(out, (3, 3), .7)+rng.normal(0, 4, out.shape)
    elif kind == "downscale50":
        out = cv2.resize(cv2.resize(out, (50, 50), interpolation=cv2.INTER_AREA), (100, 100), interpolation=cv2.INTER_LINEAR)
    elif kind == "combined":
        m = np.float32([[1, 0, 3], [0, 1, -2]])
        out = cv2.warpAffine(out, m, (100, 100), borderMode=cv2.BORDER_REPLICATE)
        out = cv2.GaussianBlur(out*.82, (3, 3), .6)+rng.normal(0, 3, out.shape)
    elif kind == "clean":
        pass
    else:
        raise ValueError(kind)
    return np.clip(out, 0, 255).astype(np.uint8)


def transform_images(images, kind, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([transform_one(np.asarray(image), kind, rng) for image in images])
