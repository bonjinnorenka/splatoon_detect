"""End-to-end parity check for the browser shape predictor on dataset images."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.start.start_common import load_gray_images, load_rows
from experiments.start.start_cross_video_experiment import shape_features
from experiments.start.start_normalized_shape_experiment import contrast_shape_features, normalized_shape_features

NODE_SCRIPT = r"""
const fs = require('fs');
const Predictor = require(process.argv[2]);
(async () => {
  const model = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const samples = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'));
  const predictor = new Predictor();
  predictor.weights = model.weights;
  predictor.bias = model.bias;
  predictor.scaler = model.scaler;
  predictor.recommendedProbabilityThreshold = model.recommended_probability_threshold;
  predictor.featureType = model.feature_type || 'binary';
  const out = [];
  for (const sample of samples) {
    const result = predictor.predict({data: new Uint8ClampedArray(sample.rgba), width: 100, height: 100});
    out.push(result.startProbability);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def main():
    rows = load_rows(); images = load_gray_images(rows)
    labels = np.asarray([r["label"] for r in rows])
    positives = np.where(labels == 1)[0]
    rng = np.random.default_rng(42)
    negatives = rng.choice(np.where(labels == 0)[0], size=200, replace=False)
    indices = np.r_[positives, negatives]
    payload = []
    for index in indices:
        gray = np.asarray(images[index], dtype=np.uint8)
        rgba = np.empty((100, 100, 4), dtype=np.uint8)
        rgba[:, :, 0] = gray; rgba[:, :, 1] = gray; rgba[:, :, 2] = gray; rgba[:, :, 3] = 255
        payload.append({"index": int(index), "rgba": rgba.reshape(-1).tolist()})
    artifact = joblib.load(ROOT/"start_detect"/"shape_logistic_model.pkl")
    model_json = json.loads((ROOT/"start_detect"/"shape_logistic_model.json").read_text())
    feature_fns = {"binary": shape_features, "normalized": normalized_shape_features, "contrast": contrast_shape_features}
    feature_fn = feature_fns[model_json.get("feature_type", "binary")]
    python_scores = artifact["model"].predict_proba(feature_fn(images[indices]))[:, 1]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        cjs = tmpdir/"shape_predictor.cjs"
        cjs.write_text((ROOT/"start_detect"/"shape_logistic_predictor_browser.js").read_text(), encoding="utf-8")
        script = tmpdir/"shape_browser_test.js"
        script.write_text(NODE_SCRIPT, encoding="utf-8")
        sample_path = tmpdir/"samples.json"
        sample_path.write_text(json.dumps(payload), encoding="utf-8")
        js_scores = np.asarray(json.loads(subprocess.check_output([
            "node", str(script), str(cjs), str(ROOT/"start_detect"/"shape_logistic_model.json"), str(sample_path)
        ], text=True)), dtype=np.float64)
    diff = np.abs(js_scores-python_scores)
    threshold = float(model_json.get("recommended_probability_threshold", .5))
    flips = ((js_scores >= threshold) != (python_scores >= threshold))
    result = {
        "threshold": threshold,
        "feature_type": model_json.get("feature_type", "binary"),
        "samples": int(len(indices)),
        "positive_samples": int(len(positives)),
        "max_abs_probability_diff": float(diff.max()),
        "mean_abs_probability_diff": float(diff.mean()),
        "threshold_decision_flips": int(np.sum(flips)),
        "positive_decision_flips": int(np.sum(flips[:len(positives)])),
    }
    print(json.dumps(result, indent=2))
    (ROOT/"experiments"/"results"/"start"/"shape_browser_model_parity.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
