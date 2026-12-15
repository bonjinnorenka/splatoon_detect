"""Label-blind temporal aggregation policies for opening weapon CNN outputs."""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from weapon_cnn.data import verify
from weapon_lamp_detect.match_data import Catalog, atomic_json, read_json
from experiments.weapon.weapon_experiments import STRESS, clean_arrays, probabilities, stress_arrays
from experiments.weapon.weapon_session_experiment import assign_rows, load_variant

POLICIES = ["mean", "quality", "median", "trim3_quality", "best_quality",
            "mean_logit", "quality_logit", "median_logit", "class_max",
            "quality_state", "trim3_quality_state"]


def slot_groups(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["match_id"], r["side"], r["slot_index"]].append(i)
    return list(groups.values())


def combine(prob_rows, quality, policy):
    p = np.asarray(prob_rows)
    q = np.asarray(quality)
    if policy == "mean":
        return p.mean(0)
    if policy in ("quality", "quality_state"):
        return np.average(p, weights=q, axis=0)
    if policy == "median":
        return np.median(p, axis=0)
    if policy == "trim3_quality":
        return p[np.argsort(-q)[:3]].mean(0)
    if policy == "trim3_quality_state":
        return p[np.argsort(-q)[:3]].mean(0)
    if policy == "best_quality":
        return p[int(q.argmax())]
    logits = np.log(np.clip(p, 1e-12, 1.))
    if policy == "mean_logit":
        return logits.mean(0)
    if policy == "quality_logit":
        return np.average(logits, weights=q, axis=0)
    if policy == "median_logit":
        return np.median(logits, axis=0)
    if policy == "class_max":
        return p.max(0)
    raise ValueError(policy)


def aggregate_eval(probs, labels, rows, policy):
    truth = []
    predicted = []
    margins = []
    for indices in slot_groups(rows):
        indices = sorted(indices, key=lambda i: rows[i]["opening_frame_ordinal"])[:5]
        q = np.array([max(.02, rows[i]["image_quality"]["weight"]) for i in indices])
        if "state" in policy:
            state_weight = {"alive": 1.0, "down": .55, "unknown": .12}
            q = q*np.array([state_weight.get(rows[i]["state"], .3) for i in indices])
        z = combine(probs[indices], q, policy)
        order = np.argsort(-z)
        truth.append(int(labels[indices[0]])); predicted.append(int(order[0]))
        margins.append(float(z[order[0]]-z[order[1]]))
    correct = np.asarray(truth) == np.asarray(predicted)
    macro = float(np.mean([np.mean(correct[np.asarray(truth) == label]) for label in np.unique(truth)]))
    return {"top1": float(correct.mean()), "macro": macro, "support": len(truth),
            "weapons": len(np.unique(truth)), "mean_margin": float(np.mean(margins)),
            "correct": correct.tolist()}


def evaluate_policies(model, dataset, rows, classes, height, width, kind):
    if kind == "clean":
        x, y = clean_arrays(dataset, rows, classes, height, width)
    else:
        x, y = stress_arrays(dataset, rows, classes, height, width, kind)
    probs = probabilities(model, x)
    return {policy: aggregate_eval(probs, y.numpy(), rows, policy) for policy in POLICIES}


def summarize(evaluation):
    kinds = [k for k in evaluation if k != "clean"]
    rows = []
    for policy in POLICIES:
        rows.append({"policy": policy,
                     "clean_top1": evaluation["clean"][policy]["top1"],
                     "clean_macro": evaluation["clean"][policy]["macro"],
                     "stress_mean_top1": float(np.mean([evaluation[k][policy]["top1"] for k in kinds])),
                     "stress_worst_top1": float(np.min([evaluation[k][policy]["top1"] for k in kinds])),
                     "stress_mean_macro": float(np.mean([evaluation[k][policy]["macro"] for k in kinds]))})
    return sorted(rows, key=lambda r: (r["stress_mean_top1"], r["stress_worst_top1"], r["clean_top1"]), reverse=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--validation-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    _, rows = verify(args.dataset)
    parts = assign_rows(rows)
    model, checkpoint = load_variant(args.checkpoint)
    classes = checkpoint["classes"]
    validation = [r for r in parts["validation"] if r["weapon_label"] in classes]
    test = [r for r in parts["test"] if r["weapon_label"] in classes]
    result = {"checkpoint": str(args.checkpoint), "checkpoint_epoch": checkpoint["epoch"],
              "policies": POLICIES, "validation_support_slots": len(slot_groups(validation)),
              "test_support_slots": len(slot_groups(test))}
    validations = {}
    for kind in ["clean"] + STRESS:
        validations[kind] = evaluate_policies(model, args.dataset, validation, classes,
                                              checkpoint["height"], checkpoint["width"], kind)
    ranking = summarize(validations)
    selected = ranking[0]["policy"]
    result.update({"validation": validations, "validation_ranking": ranking,
                   "selected_policy": selected})
    if not args.validation_only:
        tests = {}
        for kind in ["clean"] + STRESS:
            tests[kind] = evaluate_policies(model, args.dataset, test, classes,
                                            checkpoint["height"], checkpoint["width"], kind)[selected]
        result.update({"test_selected_policy": tests,
                       "test_summary": {"clean_top1": tests["clean"]["top1"],
                                        "stress_mean_top1": float(np.mean([tests[k]["top1"] for k in STRESS])),
                                        "stress_worst_top1": float(np.min([tests[k]["top1"] for k in STRESS]))}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, result)
    print("selected", selected, result.get("test_summary", "validation-only"), flush=True)


if __name__ == "__main__":
    main()
