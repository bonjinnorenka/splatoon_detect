"""Cross-recording-session weapon recognition experiment.

Unlike the original cross-match protocol, every match from one recording session
is held together.  Validation and test sessions are absent from training.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from weapon_cnn.data import training_weights, verify
from weapon_lamp_detect.match_data import atomic_json
from experiments.weapon.weapon_experiments import (
    STRESS, VariantCNN, aggregate_metrics, augment, clean_arrays, probabilities,
    stress_arrays, summarize_stress, validation_metrics,
)
from weapon_lamp_detect.match_data import Catalog

VALIDATION_SESSION = "5ffc9f005c2d4ddf"
TEST_SESSION = "19ac1c550cd7d3f5849a3836"


def session_key(row):
    return row.get("video_id") or row["match_id"].split("_")[0]


def assign_rows(rows, validation_session=VALIDATION_SESSION, test_session=TEST_SESSION):
    parts = {"train": [], "validation": [], "test": []}
    for row in rows:
        session = session_key(row)
        if session == validation_session:
            parts["validation"].append(row)
        elif session == test_session:
            parts["test"].append(row)
        else:
            parts["train"].append(row)
    if not all(parts.values()):
        raise ValueError("session splitが空です")
    return parts


def train_session_model(dataset, rows, output, *, height=64, width=96, width_mult=1.,
                        aug_profile="baseline", epochs=45, batch_size=96, threads=8,
                        seed=20261216, patience=12, label_smoothing=.04,
                        validation_session=VALIDATION_SESSION):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("実験を上書きしません")
    output.mkdir(parents=True)
    torch.set_num_threads(threads); torch.manual_seed(seed); np.random.seed(seed)
    parts = assign_rows(rows, validation_session, TEST_SESSION)
    classes = sorted({r["weapon_label"] for r in parts["train"]})
    train = [r for r in parts["train"] if r["weapon_label"] in classes]
    val = [r for r in parts["validation"] if r["weapon_label"] in classes]
    x, y = clean_arrays(dataset, train, classes, height, width)
    weights = torch.from_numpy(training_weights(train))
    model = VariantCNN(len(classes), width_mult)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00008)
    best_rank = None; best_epoch = 0; history = []; started = time.perf_counter()
    validation_cache = {}
    print("session train", output.name, len(train), "crops", len(val), "val crops", len(classes), "classes", flush=True)
    for epoch in range(1, epochs+1):
        tick = time.perf_counter(); model.train(); loss_sum = 0.; total = 0
        sampled = torch.multinomial(weights, len(train), replacement=True)
        for indices in sampled.split(batch_size):
            batch = augment(x[indices].float()/255, aug_profile)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), y[indices], label_smoothing=label_smoothing)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step(); loss_sum += float(loss.detach())*len(indices); total += len(indices)
        val_results = validation_metrics(model, dataset, val, classes, height, width,
                                         stress=True, cache=validation_cache)
        summary = summarize_stress(val_results)
        rank = (summary["clean_macro"], summary["clean_top1"], summary["stress_mean_top1"],
                summary["stress_mean_raw_top1"], summary["stress_worst_raw_top1"], summary["clean_raw_top1"])
        record = {"epoch": epoch, "train_loss": loss_sum/total, "validation_summary": summary,
                  "validation": val_results, "seconds": time.perf_counter()-tick}
        if best_rank is None or rank > best_rank:
            best_rank = rank; best_epoch = epoch
            torch.save({"state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()},
                        "epoch": epoch, "classes": classes, "height": height, "width": width,
                        "width_mult": width_mult, "validation_summary": summary}, output/"best.pt")
        scheduler.step(); history.append(record)
        atomic_json(output/"history.json", {"status": "training", "best_epoch": best_epoch, "epochs": history})
        print(f"{output.name} ep{epoch:03d}: clean={summary['clean_top1']:.2%} raw={summary['clean_raw_top1']:.2%}; stress mean/worst={summary['stress_mean_top1']:.2%}/{summary['stress_worst_top1']:.2%}; best={best_epoch}", flush=True)
        if epoch >= 12 and epoch-best_epoch >= patience:
            break
    result = {"status": "complete", "best_epoch": best_epoch, "elapsed_seconds": time.perf_counter()-started,
              "epochs": history, "settings": {"height": height, "width": width, "width_mult": width_mult,
              "aug_profile": aug_profile, "epochs": epochs, "batch_size": batch_size, "seed": seed,
              "parameters": sum(p.numel() for p in model.parameters()),
              "validation_session": validation_session, "test_session": TEST_SESSION}}
    atomic_json(output/"history.json", result)
    return result


def load_variant(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = VariantCNN(len(checkpoint["classes"]), checkpoint.get("width_mult", 1.))
    model.load_state_dict(checkpoint["state_dict"], strict=True); model.eval()
    return model, checkpoint


def evaluate_session_model(dataset, rows, checkpoint_path, output, threads=8):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("評価を上書きしません")
    output.mkdir(parents=True)
    torch.set_num_threads(threads)
    model, checkpoint = load_variant(checkpoint_path)
    classes = checkpoint["classes"]
    parts = assign_rows(rows)
    test = [r for r in parts["test"] if r["weapon_label"] in classes]
    validation = [r for r in parts["validation"] if r["weapon_label"] in classes]
    catalog = Catalog(catalog_path=dataset/"catalog.json")
    result = {"checkpoint": str(checkpoint_path), "checkpoint_epoch": checkpoint["epoch"],
              "validation_session": VALIDATION_SESSION, "test_session": TEST_SESSION,
              "test_match_slots": len({(r["match_id"], r["side"], r["slot_index"]) for r in test}),
              "test_crops": len(test), "test_weapons": len({r["weapon_label"] for r in test})}
    cache = {}
    for split, selected in [("validation", validation), ("test", test)]:
        split_result = {}
        for kind in ["clean"] + STRESS:
            if kind == "clean":
                x, y = clean_arrays(dataset, selected, classes, checkpoint["height"], checkpoint["width"])
            else:
                x, y = stress_arrays(dataset, selected, classes, checkpoint["height"], checkpoint["width"], kind)
            probs = probabilities(model, x)
            split_result[kind] = aggregate_metrics(probs, y.numpy(), selected, catalog, classes)
        result[split] = split_result
        result[split+"_summary"] = summarize_stress(split_result)
    x, _ = clean_arrays(dataset, test[:8], classes, checkpoint["height"], checkpoint["width"])
    with torch.inference_mode():
        batch = x.float()/255
        for _ in range(8): model(batch)
        timings = []
        for _ in range(50):
            tick = time.perf_counter(); model(batch); timings.append((time.perf_counter()-tick)*1000)
    result["cpu_latency_ms_batch8"] = {"median": float(np.median(timings)), "p95": float(np.percentile(timings, 95))}
    atomic_json(output/"report.json", result)
    print("test summary", result["test_summary"], "clean", result["test"]["clean"]["top1"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("train")
    a.add_argument("dataset", type=Path); a.add_argument("--output", type=Path, required=True)
    a.add_argument("--height", type=int, default=64); a.add_argument("--width", type=int, default=96)
    a.add_argument("--width-mult", type=float, default=1.)
    a.add_argument("--augment", default="baseline", choices=["baseline", "baseline_noflip", "light", "light_noflip", "strong"])
    a.add_argument("--epochs", type=int, default=45); a.add_argument("--threads", type=int, default=8)
    a.add_argument("--seed", type=int, default=20261216)
    a.add_argument("--label-smoothing", type=float, default=.04)
    b = sub.add_parser("evaluate")
    b.add_argument("dataset", type=Path); b.add_argument("--checkpoint", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True); b.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    _, rows = verify(args.dataset)
    if args.command == "train":
        train_session_model(args.dataset, rows, args.output, height=args.height, width=args.width,
                            width_mult=args.width_mult, aug_profile=args.augment,
                            epochs=args.epochs, threads=args.threads, seed=args.seed,
                            label_smoothing=args.label_smoothing)
    else:
        evaluate_session_model(args.dataset, rows, args.checkpoint, args.output, args.threads)


if __name__ == "__main__":
    main()
