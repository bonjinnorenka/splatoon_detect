"""Temporal attention-pooling weapon recognizer over the fixed first five frames."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from weapon_cnn.data import verify
from weapon_lamp_detect.build_dataset import cv2_read
from weapon_lamp_detect.match_data import atomic_json
from experiments.weapon.weapon_experiments import (
    STRESS, VariantCNN, augment, image_input, summarize_stress, transform_one,
)
from experiments.weapon.weapon_session_experiment import assign_rows


def slot_samples(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["match_id"], row["side"], row["slot_index"]), []).append(row)
    samples = []
    for group in groups.values():
        group = sorted(group, key=lambda r: r["opening_frame_ordinal"])[:5]
        if len(group) == 5:
            samples.append(group)
    return samples


def temporal_arrays(dataset, rows, classes, height, width, kind="clean", seed=20261216):
    labels = {w: i for i, w in enumerate(classes)}
    rng = np.random.default_rng(seed + sum(map(ord, kind)))
    xs, ys, qs = [], [], []
    for group in slot_samples(rows):
        frames = []
        quality = []
        for row in group:
            image = cv2_read(Path(dataset)/row["crop"])
            image = transform_one(image, kind, rng)
            frames.append(image_input(image, height, width))
            quality.append(max(.02, row["image_quality"]["weight"]))
        xs.append(np.stack(frames)); ys.append(labels[group[0]["weapon_label"]])
        qs.append(np.asarray(quality, np.float32))
    return (torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long),
            torch.from_numpy(np.stack(qs)), list(slot_samples(rows)))


class TemporalWeaponCNN(nn.Module):
    def __init__(self, classes, width_mult=1.0, use_quality=True):
        super().__init__()
        base = VariantCNN(classes, width_mult)
        self.encoder = base.features
        embedding = (96 if width_mult < 1.5 else round(96*width_mult))*6
        self.attention = nn.Sequential(nn.Linear(embedding, 96), nn.ReLU(), nn.Linear(96, 1))
        self.classifier = nn.Sequential(nn.Linear(embedding, 256), nn.ReLU(), nn.Dropout(.15), nn.Linear(256, classes))
        self.use_quality = use_quality

    def encode(self, rgb):
        gray = (rgb*rgb.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        local = (gray-F.avg_pool2d(gray, 7, stride=1, padding=3)).clamp(-.5, .5)*2
        return self.encoder(torch.cat((rgb*2-1, local), dim=1)).flatten(1)

    def forward(self, x, quality):
        batch, frames = x.shape[:2]
        flat = x.reshape(batch*frames, *x.shape[2:])
        emb = self.encode(flat).reshape(batch, frames, -1)
        logits = self.attention(emb).squeeze(-1)
        if self.use_quality:
            logits = logits+torch.log(quality.clamp(.02, 1.))
        weights = logits.softmax(1)
        pooled = (weights.unsqueeze(-1)*emb).sum(1)
        return self.classifier(pooled), weights


def metrics_from_probs(probs, labels):
    order = np.argsort(-probs, axis=1)
    correct = order[:, 0] == labels
    macro = float(np.mean([np.mean(correct[labels == label]) for label in np.unique(labels)]))
    top3 = float(np.mean([label in row[:3] for label, row in zip(labels, order)]))
    top5 = float(np.mean([label in row[:5] for label, row in zip(labels, order)]))
    log_loss = float(-np.log(probs[np.arange(len(labels)), labels].clip(1e-12)).mean())
    return {"top1": float(correct.mean()), "top3": top3, "top5": top5, "macro": macro,
            "raw_top1": float(correct.mean()), "raw_top3": top3, "raw_log_loss": log_loss,
            "support": int(len(labels)), "weapons": len(np.unique(labels)), "correct": correct.tolist()}


@torch.inference_mode()
def temporal_probs(model, x, quality, batch_size=64):
    model.eval(); out = []
    for start in range(0, len(x), batch_size):
        logits, _ = model(x[start:start+batch_size].float()/255, quality[start:start+batch_size])
        out.append(logits.softmax(1))
    return torch.cat(out).numpy()


def temporal_validation(model, dataset, val_rows, classes, height, width, cache):
    results = {}
    for kind in ["clean"] + STRESS:
        if kind not in cache:
            cache[kind] = temporal_arrays(dataset, val_rows, classes, height, width, kind)[:3]
        x, y, q = cache[kind]
        results[kind] = metrics_from_probs(temporal_probs(model, x, q), y.numpy())
    return results


def train_temporal(dataset, output, *, height=64, width=96, width_mult=1., aug_profile="baseline",
                   epochs=35, batch_size=32, threads=8, seed=20261216, patience=10, init_encoder=None, init_temporal=None):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("実験を上書きしません")
    output.mkdir(parents=True)
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    _, rows = verify(dataset)
    parts = assign_rows(rows)
    classes = sorted({r["weapon_label"] for r in parts["train"]})
    x, y, q, _ = temporal_arrays(dataset, parts["train"], classes, height, width)
    val = [r for r in parts["validation"] if r["weapon_label"] in classes]
    counts = np.bincount(y.numpy(), minlength=len(classes))
    class_weight = torch.tensor((counts.sum()/np.maximum(counts, 1)).astype(np.float32))
    class_weight = class_weight/class_weight.mean()
    model = TemporalWeaponCNN(len(classes), width_mult)
    if init_encoder:
        checkpoint = torch.load(init_encoder, map_location="cpu", weights_only=True)
        encoder_state = {k[len("features."):]: v for k, v in checkpoint["state_dict"].items()
                         if k.startswith("features.")}
        model.encoder.load_state_dict(encoder_state, strict=True)
        print("initialized encoder from", init_encoder, flush=True)
    if init_temporal:
        checkpoint = torch.load(init_temporal, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        print("initialized temporal model from", init_temporal, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00006)
    best = None; best_epoch = 0; history = []; started = time.perf_counter(); cache = {}
    print("temporal train", len(x), "slots", len(classes), "classes", flush=True)
    for epoch in range(1, epochs+1):
        tick = time.perf_counter(); model.train(); loss_sum = 0.; total = 0
        order = torch.randperm(len(x))
        for indices in order.split(batch_size):
            batch = x[indices]
            flat = batch.reshape(len(indices)*5, *batch.shape[2:]).float()/255
            flat = augment(flat, aug_profile)
            batch = flat.reshape(batch.shape)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(batch, q[indices])
            loss = F.cross_entropy(logits, y[indices], weight=class_weight, label_smoothing=.03)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step(); loss_sum += float(loss.detach())*len(indices); total += len(indices)
        val_results = temporal_validation(model, dataset, val, classes, height, width, cache)
        summary = summarize_stress(val_results)
        rank = (summary["clean_macro"], summary["clean_top1"], summary["stress_mean_top1"], summary["stress_worst_top1"])
        record = {"epoch": epoch, "train_loss": loss_sum/total, "validation_summary": summary,
                  "validation": val_results, "seconds": time.perf_counter()-tick}
        if best is None or rank > best:
            best = rank; best_epoch = epoch
            torch.save({"state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()},
                        "epoch": epoch, "classes": classes, "height": height, "width": width,
                        "width_mult": width_mult, "architecture": "temporal_attention_v1",
                        "validation_summary": summary}, output/"best.pt")
        scheduler.step(); history.append(record)
        atomic_json(output/"history.json", {"status": "training", "best_epoch": best_epoch, "epochs": history})
        print(f"temporal ep{epoch:03d}: clean={summary['clean_top1']:.2%} macro={summary['clean_macro']:.2%}; stress={summary['stress_mean_top1']:.2%}/{summary['stress_worst_top1']:.2%}; best={best_epoch}", flush=True)
        if epoch >= 20 and epoch-best_epoch >= patience:
            break
    result = {"status": "complete", "best_epoch": best_epoch, "elapsed_seconds": time.perf_counter()-started,
              "epochs": history, "settings": {"height": height, "width": width, "width_mult": width_mult,
              "aug_profile": aug_profile, "parameters": sum(p.numel() for p in model.parameters())}}
    atomic_json(output/"history.json", result)
    return result


def load_temporal(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "temporal_attention_v1":
        raise ValueError("temporal checkpointではありません")
    model = TemporalWeaponCNN(len(checkpoint["classes"]), checkpoint.get("width_mult", 1.))
    model.load_state_dict(checkpoint["state_dict"], strict=True); model.eval()
    return model, checkpoint


def evaluate_temporal(dataset, checkpoint_path, output, threads=8):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("評価を上書きしません")
    output.mkdir(parents=True)
    torch.set_num_threads(threads)
    _, rows = verify(dataset); parts = assign_rows(rows)
    model, checkpoint = load_temporal(checkpoint_path); classes = checkpoint["classes"]
    result = {"checkpoint": str(checkpoint_path), "checkpoint_epoch": checkpoint["epoch"]}
    for split in ["validation", "test"]:
        selected = [r for r in parts[split] if r["weapon_label"] in classes]
        split_result = {}
        for kind in ["clean"] + STRESS:
            x, y, q, _ = temporal_arrays(dataset, selected, classes, checkpoint["height"], checkpoint["width"], kind)
            split_result[kind] = metrics_from_probs(temporal_probs(model, x, q), y.numpy())
        result[split] = split_result; result[split+"_summary"] = summarize_stress(split_result)
    atomic_json(output/"report.json", result)
    print("test", result["test_summary"], "clean", result["test"]["clean"]["top1"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("train"); a.add_argument("dataset", type=Path); a.add_argument("--output", type=Path, required=True)
    a.add_argument("--height", type=int, default=64); a.add_argument("--width", type=int, default=96)
    a.add_argument("--width-mult", type=float, default=1.); a.add_argument("--augment", default="baseline")
    a.add_argument("--epochs", type=int, default=35); a.add_argument("--threads", type=int, default=8)
    a.add_argument("--init-encoder", type=Path)
    a.add_argument("--init-temporal", type=Path)
    b = sub.add_parser("evaluate"); b.add_argument("dataset", type=Path); b.add_argument("--checkpoint", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True); b.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    if args.command == "train":
        train_temporal(args.dataset, args.output, height=args.height, width=args.width,
                       width_mult=args.width_mult, aug_profile=args.augment, epochs=args.epochs,
                       threads=args.threads, init_encoder=args.init_encoder, init_temporal=args.init_temporal)
    else:
        evaluate_temporal(args.dataset, args.checkpoint, args.output, args.threads)


if __name__ == "__main__":
    main()
