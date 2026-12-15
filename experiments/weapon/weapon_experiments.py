"""Weapon-opening CNN validation experiments.

Keeps the fixed whole-match protocol, never uses test rows for model selection,
and adds validation robustness stress tests for unknown-video conditions.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from torch import nn
from torch.nn import functional as F

from weapon_cnn.data import training_weights, verify
from weapon_cnn.model import Residual
from weapon_lamp_detect.build_dataset import cv2_read
from weapon_lamp_detect.region_matcher import weapon_region
from weapon_lamp_detect.match_data import Catalog, atomic_json, read_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "results" / "weapon"


def image_input(crop, height, width):
    region = weapon_region(crop, False)
    return cv2.cvtColor(cv2.resize(region, (width, height), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB).transpose(2, 0, 1).copy()


def transform_one(image, kind, rng):
    h, w = image.shape[:2]
    if kind == "clean":
        return image
    scale, dx, dy, gain, bias, jpeg, noise = 1., 0., 0., 1., 0., None, 0.
    blur = False
    if kind == "shift2":
        dx, dy = rng.uniform(-2, 2, 2)
    elif kind == "scale92":
        scale = .92
    elif kind == "scale108":
        scale = 1.08
    elif kind == "dark":
        gain, bias = .78, -8.
    elif kind == "jpeg30":
        jpeg = 30
    elif kind == "blur_noise":
        blur, noise = True, 2.0
    elif kind == "combined":
        scale = rng.uniform(.92, 1.08); dx, dy = rng.uniform(-3, 3, 2)
        gain = rng.uniform(.82, 1.15); bias = rng.uniform(-6, 6)
        jpeg = 35; noise = 1.2
    else:
        raise ValueError(kind)
    matrix = np.array([[scale, 0, (1-scale)*w/2+dx], [0, scale, (1-scale)*h/2+dy]], np.float32)
    out = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    out = np.clip(out.astype(np.float32)*gain+bias, 0, 255).astype(np.uint8)
    if blur:
        out = cv2.GaussianBlur(out, (3, 3), .5)
    if noise:
        out = np.clip(out.astype(np.float32)+rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    if jpeg is not None:
        ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        if ok:
            out = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return out


STRESS = ["shift2", "scale92", "scale108", "dark", "jpeg30", "blur_noise", "combined"]


def stress_arrays(dataset, rows, classes, height, width, kind, seed=20261216):
    rng = np.random.default_rng(seed + sum(map(ord, kind)))
    labels = {w: i for i, w in enumerate(classes)}
    x = torch.from_numpy(np.stack([
        image_input(transform_one(cv2_read(Path(dataset)/r["crop"]), kind, rng), height, width)
        for r in rows]))
    y = torch.tensor([labels[r["weapon_label"]] for r in rows], dtype=torch.long)
    return x, y


def clean_arrays(dataset, rows, classes, height, width):
    labels = {w: i for i, w in enumerate(classes)}
    x = torch.from_numpy(np.stack([image_input(cv2_read(Path(dataset)/r["crop"]), height, width) for r in rows]))
    y = torch.tensor([labels[r["weapon_label"]] for r in rows], dtype=torch.long)
    return x, y


class VariantCNN(nn.Module):
    def __init__(self, classes, width_mult=1.0):
        super().__init__()
        c = [max(8, round(v*width_mult)) for v in (16, 16, 32, 64, 96)]
        self.features = nn.Sequential(
            nn.Conv2d(4, c[0], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(),
            Residual(c[0], c[1], 1), Residual(c[1], c[2], 2), Residual(c[2], c[3], 2), Residual(c[3], c[4], 2),
            nn.AdaptiveAvgPool2d((2, 3)))
        hidden = 256 if width_mult < 1.5 else 320
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c[4]*6, hidden), nn.ReLU(),
                                  nn.Dropout(.15), nn.Linear(hidden, classes))

    def forward(self, rgb):
        gray = (rgb*rgb.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        local = (gray-F.avg_pool2d(gray, 7, stride=1, padding=3)).clamp(-.5, .5)*2
        return self.head(self.features(torch.cat((rgb*2-1, local), dim=1)))


def augment(rgb, profile):
    n = rgb.shape[0]; device = rgb.device
    flip_p = .5
    if profile == "baseline":
        degrees, scale_lo, scale_hi, translate = 5., .92, 1.08, .055
        sat_lo, sat_hi, gain_lo, gain_hi, blur_p, noise = .8, 1.2, .8, 1.2, .12, 0.
    elif profile == "baseline_noflip":
        degrees, scale_lo, scale_hi, translate = 5., .92, 1.08, .055
        sat_lo, sat_hi, gain_lo, gain_hi, blur_p, noise = .8, 1.2, .8, 1.2, .12, 0.
        flip_p = 0.
    elif profile == "light":
        degrees, scale_lo, scale_hi, translate = 3., .95, 1.05, .03
        sat_lo, sat_hi, gain_lo, gain_hi, blur_p, noise = .9, 1.1, .9, 1.1, .05, 0.
    elif profile == "light_noflip":
        degrees, scale_lo, scale_hi, translate = 3., .95, 1.05, .03
        sat_lo, sat_hi, gain_lo, gain_hi, blur_p, noise = .9, 1.1, .9, 1.1, .05, 0.
        flip_p = 0.
    elif profile == "strong":
        degrees, scale_lo, scale_hi, translate = 8., .88, 1.14, .08
        sat_lo, sat_hi, gain_lo, gain_hi, blur_p, noise = .65, 1.35, .68, 1.28, .2, .012
    else:
        raise ValueError(profile)
    angle = (torch.rand(n, device=device)*2-1)*degrees*np.pi/180
    scale = scale_lo+(scale_hi-scale_lo)*torch.rand(n, device=device)
    flip = torch.where(torch.rand(n, device=device)<flip_p, -1., 1.)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = angle.cos()*scale*flip; theta[:, 0, 1] = -angle.sin()*scale
    theta[:, 1, 0] = angle.sin()*scale*flip; theta[:, 1, 1] = angle.cos()*scale
    theta[:, :, 2] = (torch.rand(n, 2, device=device)*2-1)*translate
    rgb = F.grid_sample(rgb, F.affine_grid(theta, rgb.shape, align_corners=False),
                        padding_mode="border", align_corners=False)
    mean = rgb.mean(dim=1, keepdim=True)
    saturation = sat_lo+(sat_hi-sat_lo)*torch.rand(n, 1, 1, 1, device=device)
    gain = gain_lo+(gain_hi-gain_lo)*torch.rand(n, 1, 1, 1, device=device)
    channels = .95+.1*torch.rand(n, 3, 1, 1, device=device)
    rgb = (mean+(rgb-mean)*saturation)*gain*channels
    blur = (torch.rand(n, 1, 1, 1, device=device)<blur_p).float()
    rgb = rgb*(1-blur)+F.avg_pool2d(rgb, 3, stride=1, padding=1)*blur
    if noise:
        rgb = rgb+torch.randn_like(rgb)*noise
    flash = (torch.rand(n, 1, 1, 1, device=device)<.1).float()*torch.rand(n, 1, 1, 1, device=device)*.2
    return (rgb*(1-flash)+flash).clamp(0, 1)


@torch.inference_mode()
def probabilities(model, x, batch_size=128):
    model.eval()
    return torch.cat([model(x[start:start+batch_size].float()/255).softmax(1)
                      for start in range(0, len(x), batch_size)]).numpy()


def slot_rows(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["match_id"], r["side"], r["slot_index"]].append(i)
    return list(groups.values())


def aggregate_metrics(probs, labels, rows, catalog, classes, policy="quality", frames=5):
    labels = np.asarray(labels)
    truth, predicted, top3, top5, margins, class_correct = [], [], [], [], [], []
    class_names = list(classes)
    for indices in slot_rows(rows):
        indices = sorted(indices, key=lambda i: rows[i]["opening_frame_ordinal"])[:frames]
        weight = (np.array([max(.02, rows[i]["image_quality"]["weight"]) for i in indices])
                  if policy == "quality" else None)
        p = np.average(probs[indices], weights=weight, axis=0)
        order = np.argsort(-p)
        expected = int(labels[indices[0]])
        truth.append(expected); predicted.append(int(order[0]))
        top3.append(expected in order[:3]); top5.append(expected in order[:5])
        expected_weapon = rows[indices[0]]["weapon_label"]
        # protocol class order is canonical label order; use it for exact class comparison.
        predicted_weapon = class_names[int(order[0])] if len(class_names) > int(order[0]) else expected_weapon
        class_correct.append(catalog.entries[expected_weapon]["weapon_class"] ==
                             catalog.entries.get(predicted_weapon, catalog.entries[expected_weapon])["weapon_class"])
        margins.append(float(p[order[0]]-p[order[1]]))
    truth = np.asarray(truth); predicted = np.asarray(predicted)
    correct = truth == predicted
    macro = float(np.mean([np.mean(correct[truth == label]) for label in np.unique(truth)]))
    frame_order = probs.argsort(1)[:, ::-1]
    raw_top1 = float(np.mean(frame_order[:, 0] == labels))
    raw_top3 = float(np.mean([label in row[:3] for label, row in zip(labels, frame_order)]))
    raw_log_loss = float(-np.log(probs[np.arange(len(labels)), labels].clip(1e-12)).mean())
    return {"top1": float(correct.mean()), "top3": float(np.mean(top3)), "top5": float(np.mean(top5)),
            "raw_top1": raw_top1, "raw_top3": raw_top3, "raw_log_loss": raw_log_loss,
            "class_top1": float(np.mean(class_correct)), "macro": macro,
            "support": int(len(truth)), "weapons": int(len(np.unique(truth))),
            "mean_margin": float(np.mean(margins))}


def validation_metrics(model, dataset, val_rows, classes, height, width, stress=False, cache=None):
    results = {}
    kinds = ["clean"] + (STRESS if stress else [])
    catalog = Catalog(catalog_path=Path(dataset)/"catalog.json")
    for kind in kinds:
        key = (str(Path(dataset).resolve()), kind, height, width, len(val_rows))
        if cache is not None and key in cache:
            x, y = cache[key]
        elif kind == "clean":
            x, y = clean_arrays(dataset, val_rows, classes, height, width)
        else:
            x, y = stress_arrays(dataset, val_rows, classes, height, width, kind)
        if cache is not None:
            cache[key] = (x, y)
        probs = probabilities(model, x)
        results[kind] = aggregate_metrics(probs, y.numpy(), val_rows, catalog, classes)
    return results


def summarize_stress(results):
    keys = [k for k in results if k != "clean"]
    return {"clean_top1": results["clean"]["top1"], "clean_macro": results["clean"]["macro"],
            "stress_mean_top1": float(np.mean([results[k]["top1"] for k in keys])),
            "stress_worst_top1": float(np.min([results[k]["top1"] for k in keys])),
            "stress_mean_macro": float(np.mean([results[k]["macro"] for k in keys])),
            "stress_worst_macro": float(np.min([results[k]["macro"] for k in keys])),
            "clean_raw_top1": results["clean"]["raw_top1"],
            "stress_mean_raw_top1": float(np.mean([results[k]["raw_top1"] for k in keys])),
            "stress_worst_raw_top1": float(np.min([results[k]["raw_top1"] for k in keys])),
            "clean_log_loss": results["clean"]["raw_log_loss"]}


def train_variant(dataset, protocol_path, output, *, height=64, width=96, width_mult=1.,
                  aug_profile="baseline", epochs=45, batch_size=96, threads=8, seed=20261216,
                  patience=12, label_smoothing=.04):
    dataset, protocol_path, output = map(lambda p: Path(p).resolve(), (dataset, protocol_path, output))
    if output.exists():
        raise ValueError("実験を上書きしません")
    output.mkdir(parents=True)
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    metadata, rows = verify(dataset)
    protocol = read_json(protocol_path)
    parts = {k: set(v) for k, v in protocol["match_ids"].items()}
    train = [r for r in rows if r["match_id"] in parts["train"]]
    val = [r for r in rows if r["match_id"] in parts["validation"]]
    classes = protocol["classes"]
    x, y = clean_arrays(dataset, train, classes, height, width)
    weights = torch.from_numpy(training_weights(train))
    model = VariantCNN(len(classes), width_mult)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00008)
    history = []; best_rank = None; best_epoch = 0; best_state = None; started = time.perf_counter()
    print("train variant", output.name, len(train), "crops", height, width, width_mult, aug_profile, flush=True)
    for epoch in range(1, epochs+1):
        tick = time.perf_counter(); model.train(); loss_sum = 0.; total = 0
        sampled = torch.multinomial(weights, len(train), replacement=True)
        for indices in sampled.split(batch_size):
            batch = augment(x[indices].float()/255, aug_profile)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), y[indices], label_smoothing=label_smoothing)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step(); loss_sum += float(loss.detach())*len(indices); total += len(indices)
        # Model selection uses clean validation first and stress robustness as a tie-breaker.
        if epoch == 1:
            validation_cache = {}
        val_results = validation_metrics(model, dataset, val, classes, height, width, stress=True, cache=validation_cache)
        summary = summarize_stress(val_results)
        rank = (summary["clean_macro"], summary["clean_top1"], summary["stress_mean_top1"], summary["stress_mean_raw_top1"], summary["stress_worst_raw_top1"], summary["clean_raw_top1"])
        record = {"epoch": epoch, "train_loss": loss_sum/total, "validation_summary": summary,
                  "validation": val_results, "seconds": time.perf_counter()-tick,
                  "learning_rate": scheduler.get_last_lr()[0]}
        if best_rank is None or rank > best_rank:
            best_rank = rank; best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save({"state_dict": best_state, "epoch": epoch, "classes": classes,
                        "height": height, "width": width, "width_mult": width_mult,
                        "validation_summary": summary}, output/"best.pt")
        scheduler.step(); history.append(record)
        atomic_json(output/"history.json", {"status": "training", "best_epoch": best_epoch, "epochs": history})
        print(f"{output.name} epoch {epoch:03d}: clean={summary['clean_top1']:.3%}/macro={summary['clean_macro']:.3%}, stress mean/worst={summary['stress_mean_top1']:.3%}/{summary['stress_worst_top1']:.3%}, {record['seconds']:.1f}s; best={best_epoch}", flush=True)
        if epoch >= 25 and epoch-best_epoch >= patience:
            break
    result = {"status": "complete", "best_epoch": best_epoch,
              "elapsed_seconds": time.perf_counter()-started, "epochs": history,
              "settings": {"height": height, "width": width, "width_mult": width_mult,
                           "aug_profile": aug_profile, "label_smoothing": label_smoothing,
                           "epochs": epochs, "batch_size": batch_size, "seed": seed,
                           "parameters": sum(p.numel() for p in model.parameters()),
                           "selection": "validation clean macro/top1, then stress mean/worst; test untouched"}}
    atomic_json(output/"history.json", result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--width-mult", type=float, default=1.)
    p.add_argument("--augment", default="baseline", choices=["baseline", "light", "strong"])
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261216)
    args = p.parse_args()
    train_variant(args.dataset, args.protocol, args.output, height=args.height, width=args.width,
                  width_mult=args.width_mult, aug_profile=args.augment, epochs=args.epochs,
                  batch_size=args.batch_size, threads=args.threads, seed=args.seed)


if __name__ == "__main__":
    main()
