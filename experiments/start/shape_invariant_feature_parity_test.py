"""Numerically compare invariant browser feature extraction with Python."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.start.start_normalized_shape_experiment import contrast_shape_features, normalized_shape_features

NODE_SCRIPT = r"""
const Predictor = require(process.argv[2]);
const width = 100, height = 100;
const rgba = new Uint8ClampedArray(width*height*4);
let seed = 123456789;
for (let i=0;i<width*height;i++) {
  seed = (1664525*seed + 1013904223) >>> 0;
  const v = seed & 255;
  rgba[i*4] = v; rgba[i*4+1] = v; rgba[i*4+2] = v; rgba[i*4+3] = 255;
}
const predictor = new Predictor();
process.stdout.write(JSON.stringify({
  normalized: predictor.extractInvariantFeatures({data: rgba, width, height}, false),
  contrast: predictor.extractInvariantFeatures({data: rgba, width, height}, true)
}));
"""


def reference_input():
    seed = 123456789
    gray = np.empty(100*100, dtype=np.uint8)
    for i in range(len(gray)):
        seed = (1664525*seed+1013904223) & 0xffffffff
        gray[i] = seed & 255
    return gray.reshape(100, 100)


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        cjs = tmpdir/"shape_predictor.cjs"
        cjs.write_text((ROOT/"start_detect"/"shape_logistic_predictor_browser.js").read_text(), encoding="utf-8")
        script = tmpdir/"invariant_test.js"
        script.write_text(NODE_SCRIPT, encoding="utf-8")
        js = json.loads(subprocess.check_output(["node", str(script), str(cjs)], text=True))
    image = reference_input()[None]
    result = {}
    ok = True
    for name, fn in [("normalized", normalized_shape_features), ("contrast", contrast_shape_features)]:
        py = fn(image)[0]
        diff = np.abs(np.asarray(js[name], dtype=np.float64)-py)
        result[name] = {"feature_count": int(len(py)), "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}
        ok &= len(js[name]) == len(py) and diff.max() <= 0.02
    print(json.dumps(result, indent=2))
    if not ok:
        raise SystemExit("invariant feature mismatch")


if __name__ == "__main__":
    main()
