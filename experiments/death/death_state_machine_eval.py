"""Validate edge-triggered Death Detect postprocessing from saved HOG+RBF scores."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.death.death_experiment import OUT, state_machine_event_metrics, write_json

STRESS = ["shift3", "shift6", "scale90", "scale110", "dark", "bright", "jpeg25", "blur_noise", "combined"]


def evaluate(z, split, threshold, enter, exit_):
    kinds = ["clean"]+STRESS
    by_kind = {}
    f1s = []
    for kind in kinds:
        metric = state_machine_event_metrics(z[f"{split}_frames"], z[f"{split}_labels"], z[f"{split}_{kind}"],
                                             threshold=threshold, enter_consecutive=enter,
                                             exit_consecutive=exit_)
        by_kind[kind] = metric
        p, r = metric["precision"], metric["recall"]
        f1s.append(0. if p+r == 0 else 2*p*r/(p+r))
    return {"enter_consecutive": enter, "exit_consecutive": exit_,
            "mean_event_f1": float(np.mean(f1s)), "worst_event_f1": float(np.min(f1s)),
            "mean_precision": float(np.mean([by_kind[k]["precision"] for k in kinds])),
            "mean_recall": float(np.mean([by_kind[k]["recall"] for k in kinds])),
            "by_kind": by_kind}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, default=OUT/"death_hog_rbf_scores.npz")
    parser.add_argument("--deploy", type=Path, default=OUT/"death_deploy_postprocess.json")
    parser.add_argument("--output", type=Path, default=OUT/"death_state_machine_eval.json")
    args = parser.parse_args()
    z = np.load(args.scores)
    deploy = json.loads(args.deploy.read_text())
    threshold = deploy["selection"]["threshold"]
    validation = []
    for enter in [1, 2, 3]:
        for exit_ in [1, 2, 3, 5, 10]:
            validation.append(evaluate(z, "validation", threshold, enter, exit_))
    metric_best = max(r["mean_event_f1"] for r in validation)
    tied = [r for r in validation if abs(r["mean_event_f1"]-metric_best) < 1e-12]
    recommended = next(r for r in validation if r["enter_consecutive"] == 1 and r["exit_consecutive"] == 3)
    test = []
    for enter, exit_ in [(1, 3), (2, 3), (2, 5), (3, 5)]:
        test.append(evaluate(z, "test", threshold, enter, exit_))
    result = {"threshold": threshold,
              "selection_policy": "enter/exit compared only on validation clean+stress; enter=1 was best, exit>=2 was effectively tied, and exit=3 is the fixed practical debounce choice",
              "validation_variants": validation,
              "validation_metric_ties": [{"enter_consecutive": r["enter_consecutive"], "exit_consecutive": r["exit_consecutive"], "mean_event_f1": r["mean_event_f1"]} for r in tied],
              "recommended": recommended, "test_variants": test}
    write_json(args.output, result)
    print("wrote", args.output, "recommended", recommended["enter_consecutive"], recommended["exit_consecutive"], flush=True)


if __name__ == "__main__":
    main()
