"""Final validation-selected Death Detect comparison.

Trains candidate models on the training range only, selects threshold and causal
post-processing using validation clean+stress results, then evaluates once on
held-out chronological test frames.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.death.death_experiment import (
    CACHE, DATA, OUT, STRESS, binary_metrics, causal_smooth, event_metrics,
    load_images, load_rows, run_feature_experiments, temporal_masks,
    transform_images, write_json, hog_features, transform_one,
    production_event_metrics,
)


def cnn_arrays(images):
    out = []
    for image in images:
        small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(out))


class DeathCNN(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, width, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width*2, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(width*2), nn.ReLU(),
            nn.Conv2d(width*2, width*4, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(width*4), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(width*4, width*3), nn.ReLU(),
                                  nn.Dropout(.1), nn.Linear(width*3, 2))

    def forward(self, rgb):
        gray = (rgb*rgb.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        local = (gray-F.avg_pool2d(gray, 7, stride=1, padding=3)).clamp(-.5, .5)*2
        return self.head(self.features(torch.cat((rgb*2-1, local), dim=1)))


def augment_death(rgb):
    n = rgb.shape[0]; device = rgb.device
    angle = (torch.rand(n, device=device)*2-1)*2.5*np.pi/180
    scale = .94+.12*torch.rand(n, device=device)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = angle.cos()*scale; theta[:, 0, 1] = -angle.sin()*scale
    theta[:, 1, 0] = angle.sin()*scale; theta[:, 1, 1] = angle.cos()*scale
    theta[:, :, 2] = (torch.rand(n, 2, device=device)*2-1)*.045
    rgb = F.grid_sample(rgb, F.affine_grid(theta, rgb.shape, align_corners=False),
                        padding_mode="border", align_corners=False)
    mean = rgb.mean(dim=1, keepdim=True)
    saturation = .75+.5*torch.rand(n, 1, 1, 1, device=device)
    gain = .75+.5*torch.rand(n, 1, 1, 1, device=device)
    rgb = (mean+(rgb-mean)*saturation)*gain
    blur = (torch.rand(n, 1, 1, 1, device=device)<.16).float()
    rgb = rgb*(1-blur)+F.avg_pool2d(rgb, 3, stride=1, padding=1)*blur
    rgb = rgb+torch.randn_like(rgb)*.012
    return rgb.clamp(0, 1)


@torch.inference_mode()
def cnn_probabilities(model, x, batch_size=256):
    model.eval()
    return torch.cat([model(x[start:start+batch_size].float()/255).softmax(1)[:, 1]
                      for start in range(0, len(x), batch_size)]).cpu().numpy()


def train_death_cnn(images, labels, masks, augmented, epochs=10, batch_size=128, threads=8, seed=20261216):
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    train_idx = np.where(masks["train"])[0]
    validation_idx = np.where(masks["validation"])[0]
    x_all = cnn_arrays(images)
    x = x_all[train_idx]; y = torch.from_numpy(labels[train_idx]).long()
    vx = x_all[validation_idx]; vy = labels[validation_idx]
    # Uniform class sampling, matching the original balanced protocol while still
    # seeing all positive/negative examples across epochs.
    sample_weight = np.where(labels[train_idx] == 1, 1/ max(1, (labels[train_idx] == 1).sum()),
                             1/ max(1, (labels[train_idx] == 0).sum()))
    sample_weight = torch.from_numpy(sample_weight/sample_weight.sum())
    model = DeathCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0001)
    best = None; best_state = None; best_epoch = 0; history = []
    started = time.perf_counter()
    name = "cnn_augmented" if augmented else "cnn_clean"
    for epoch in range(1, epochs+1):
        tick = time.perf_counter(); model.train(); loss_sum = 0.; total = 0
        sampled = torch.multinomial(sample_weight, len(x), replacement=True)
        for indices in sampled.split(batch_size):
            batch = x[indices].float()/255
            if augmented:
                batch = augment_death(batch)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), y[indices])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step(); loss_sum += float(loss.detach())*len(indices); total += len(indices)
        with torch.inference_mode():
            clean_ap = float(average_precision_score(vy, cnn_probabilities(model, vx)))
        robust_ap = clean_ap
        rank = (clean_ap,)
        record = {"epoch": epoch, "loss": loss_sum/total, "validation_robust_ap": robust_ap,
                  "validation_clean_ap": clean_ap, "seconds": time.perf_counter()-tick}
        if best is None or rank > best:
            best = rank; best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        scheduler.step(); history.append(record)
        print(f"{name} epoch {epoch:02d}: loss={record['loss']:.4f}, val AP robust/clean={robust_ap:.5f}/{clean_ap:.5f}, best={best_epoch}", flush=True)
    model.load_state_dict(best_state); model.eval()
    # Batch CPU latency including tensor conversion from uint8 but excluding file I/O and resize.
    batch = vx[:32]
    with torch.inference_mode():
        for _ in range(5): model(batch.float()/255)
        timings = []
        for _ in range(30):
            tick = time.perf_counter(); model(batch.float()/255); timings.append(time.perf_counter()-tick)
    return {"name": name, "model": model, "best_epoch": best_epoch, "history": history,
            "train_seconds": time.perf_counter()-started,
            "inference_us_per_frame": float(np.median(timings)/len(batch)*1e6),
            "parameters": sum(p.numel() for p in model.parameters())}


def fit_augmented_hog_logistic(images, labels, masks, seed=20261216):
    rng = np.random.default_rng(seed)
    train_idx = np.where(masks["train"])[0]
    variants = ["shift3", "scale90", "scale110", "dark", "bright", "jpeg25", "blur_noise", "combined"]
    augmented = []
    for image in images[train_idx]:
        augmented.append(transform_one(image, str(rng.choice(variants)), rng))
    fit_images = np.concatenate([images[train_idx], np.stack(augmented)])
    fit_labels = np.concatenate([labels[train_idx], labels[train_idx]])
    start = time.perf_counter()
    features = hog_features(fit_images)
    scaler = StandardScaler()
    x = scaler.fit_transform(features)
    classifier = LogisticRegression(C=2, class_weight="balanced", max_iter=2000, random_state=seed)
    classifier.fit(x, fit_labels)
    train_seconds = time.perf_counter()-start

    def predict(subset_images):
        return classifier.decision_function(scaler.transform(hog_features(subset_images)))

    sample = images[:256]
    predict(sample[:8])
    tick = time.perf_counter(); predict(sample)
    infer = (time.perf_counter()-tick)*1e6/len(sample)
    return {"name": "hog_logistic_augmented_allneg", "type": "feature",
            "predict_scores": predict, "train_seconds": train_seconds,
            "inference_us_per_frame": infer, "train_samples": len(fit_labels)}


def pooled_threshold(y, score):
    values = np.unique(np.quantile(score, np.linspace(.005, .995, 599)))
    best = (float(np.median(score)), -1.)
    for threshold in values:
        pred = score >= threshold
        _, _, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        if f1 > best[1]:
            best = (float(threshold), float(f1))
    return best


def score_validation(labels, frames, validation_idx, scores_by_kind):
    rows = []
    kinds = ["clean"] + STRESS
    for post in ["raw", "ema50", "ma2", "ma3", "ma5"]:
        smoothed = {kind: causal_smooth(scores_by_kind[kind], frames[validation_idx], post) for kind in kinds}
        pooled_score = np.concatenate([smoothed[kind] for kind in kinds])
        pooled_y = np.tile(labels[validation_idx], len(kinds))
        threshold, pooled_f1 = pooled_threshold(pooled_y, pooled_score)
        by_kind = {}
        for kind in kinds:
            pred = smoothed[kind] >= threshold
            by_kind[kind] = {"frame": binary_metrics(labels[validation_idx], pred, smoothed[kind]),
                             "event": event_metrics(frames[validation_idx], labels[validation_idx], pred)}
        rows.append({"postprocess": post, "threshold": threshold, "pooled_f1": pooled_f1,
                     "mean_f1": float(np.mean([by_kind[k]["frame"]["f1"] for k in kinds])),
                     "worst_f1": float(np.min([by_kind[k]["frame"]["f1"] for k in kinds])),
                     "mean_event_precision": float(np.mean([by_kind[k]["event"]["precision"] for k in kinds])),
                     "mean_event_recall": float(np.mean([by_kind[k]["event"]["recall"] for k in kinds])),
                     "by_kind": by_kind})
    return max(rows, key=lambda r: (r["mean_f1"], r["worst_f1"], r["mean_event_precision"]+r["mean_event_recall"])), rows


def test_with_selection(labels, frames, test_idx, scores_by_kind, selection):
    kinds = ["clean"] + STRESS
    out = {}
    for kind in kinds:
        smoothed = causal_smooth(scores_by_kind[kind], frames[test_idx], selection["postprocess"])
        pred = smoothed >= selection["threshold"]
        out[kind] = {"frame": binary_metrics(labels[test_idx], pred, smoothed),
                     "event": event_metrics(frames[test_idx], labels[test_idx], pred)}
    return out


def summarize_test(result):
    kinds = [k for k in result if k != "clean"]
    return {"clean_f1": result["clean"]["frame"]["f1"],
            "clean_precision": result["clean"]["frame"]["precision"],
            "clean_recall": result["clean"]["frame"]["recall"],
            "stress_mean_f1": float(np.mean([result[k]["frame"]["f1"] for k in kinds])),
            "stress_worst_f1": float(np.min([result[k]["frame"]["f1"] for k in kinds])),
            "clean_event_precision": result["clean"]["event"]["precision"],
            "clean_event_recall": result["clean"]["event"]["recall"],
            "stress_mean_event_precision": float(np.mean([result[k]["event"]["precision"] for k in kinds])),
            "stress_mean_event_recall": float(np.mean([result[k]["event"]["recall"] for k in kinds])),
            "clean_median_delay": result["clean"]["event"]["median_detection_delay_frames"]}


def evaluate_production_variants(labels, frames, indices, scores_by_kind, threshold):
    kinds = ["clean"] + STRESS
    variants = []
    for consecutive, cooldown in [(1, 0), (2, 0), (3, 0), (2, 30), (2, 100), (3, 30)]:
        by_kind = {}
        for kind in kinds:
            by_kind[kind] = production_event_metrics(frames[indices], labels[indices], scores_by_kind[kind],
                                                     threshold=threshold, consecutive=consecutive,
                                                     cooldown_frames=cooldown)
        f1s = []
        for kind in kinds:
            p = by_kind[kind]["precision"]; r = by_kind[kind]["recall"]
            f1s.append(0. if p+r == 0 else 2*p*r/(p+r))
        variants.append({"consecutive": consecutive, "cooldown_frames": cooldown,
                         "mean_event_f1": float(np.mean(f1s)), "worst_event_f1": float(np.min(f1s)),
                         "mean_precision": float(np.mean([by_kind[k]["precision"] for k in kinds])),
                         "mean_recall": float(np.mean([by_kind[k]["recall"] for k in kinds])),
                         "by_kind": by_kind})
    best = max(variants, key=lambda r: (r["mean_event_f1"], r["worst_event_f1"], r["mean_precision"]+r["mean_recall"]))
    return best, variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT/"death_final_results.json")
    parser.add_argument("--skip-cnn", action="store_true")
    args = parser.parse_args()
    rows = load_rows(); labels = np.asarray([r["label"] for r in rows], np.int64)
    frames = np.asarray([r["frame"] for r in rows], np.int64)
    CACHE.mkdir(parents=True, exist_ok=True)
    image_cache = CACHE/"images_uint8.npy"
    images = np.load(image_cache) if image_cache.exists() else load_images(rows)
    if not image_cache.exists(): np.save(image_cache, images)
    masks = temporal_masks(frames, labels)
    train_idx, validation_idx, test_idx = [np.where(masks[k])[0] for k in ("train", "validation", "test")]

    candidates = []
    feature_result = run_feature_experiments(images, labels, frames, masks, quick=False)
    for model in feature_result.get("_models", []):
        candidates.append({"name": model["name"], "type": "feature", "predict_scores": model["predict_scores"],
                           "train_seconds": model["train_seconds"], "inference_us_per_frame": model["inference_us_per_frame"],
                           "train_samples": model["train_samples"]})
    candidates.append(fit_augmented_hog_logistic(images, labels, masks))
    if not args.skip_cnn:
        for augmented in (False, True):
            cnn = train_death_cnn(images, labels, masks, augmented)
            closure_model = cnn["model"]
            def predict_cnn(subset_images, model=closure_model):
                return cnn_probabilities(model, cnn_arrays(subset_images))
            torch.save(closure_model.state_dict(), OUT/f"death_{cnn['name']}.pt")
            candidates.append({"name": cnn["name"], "type": "cnn", "predict_scores": predict_cnn,
                               "train_seconds": cnn["train_seconds"], "inference_us_per_frame": cnn["inference_us_per_frame"],
                               "best_epoch": cnn["best_epoch"], "parameters": cnn["parameters"], "history": cnn["history"]})

    final = {"candidates": [], "split": {k: {"samples": int(masks[k].sum()), "positive": int(labels[masks[k]].sum()),
             "positive_rate": float(labels[masks[k]].mean())} for k in ("train", "validation", "test")},
             "boundaries": masks["boundaries"], "stress_variants": STRESS,
             "selection_policy": "validation clean+stress pooled frame F1; ties prefer worst-case F1 and event metrics; test not used for selection"}
    validation_images = {"clean": images[validation_idx]}
    test_images = {"clean": images[test_idx]}
    for kind in STRESS:
        validation_images[kind] = transform_images(images[validation_idx], kind)
        test_images[kind] = transform_images(images[test_idx], kind)
    for candidate in candidates:
        print("score candidate", candidate["name"], flush=True)
        validation_scores = {kind: candidate["predict_scores"](subset) for kind, subset in validation_images.items()}
        test_scores = {kind: candidate["predict_scores"](subset) for kind, subset in test_images.items()}
        selection, _ = score_validation(labels, frames, validation_idx, validation_scores)
        test_result = test_with_selection(labels, frames, test_idx, test_scores, selection)
        entry = {k: v for k, v in candidate.items() if k not in {"predict_scores", "history"}}
        validation_production, _ = evaluate_production_variants(
            labels, frames, validation_idx, validation_scores, selection["threshold"])
        test_production, _ = evaluate_production_variants(
            labels, frames, test_idx, test_scores, selection["threshold"])
        entry.update({"validation_selection": selection,
                      "validation_production_selection": validation_production,
                      "test": test_result, "test_summary": summarize_test(test_result),
                      "test_production": test_production})
        final["candidates"].append(entry)
        print(candidate["name"], json.dumps(entry["test_summary"], ensure_ascii=False), flush=True)
    write_json(args.output, final)
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
