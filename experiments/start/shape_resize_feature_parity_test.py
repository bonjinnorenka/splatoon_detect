"""Numerically compare shape_logistic_predictor_browser.js with the Python features."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.start.start_cross_video_experiment import shape_features

NODE_SCRIPT = r"""
global.document = {createElement: () => ({getContext: () => ({createImageData: (w, h) => ({data: new Uint8ClampedArray(w*h*4), width: w, height: h})})})};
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
process.stdout.write(JSON.stringify(predictor.extractFeatures({data: rgba, width, height})));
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
        script = tmpdir/"shape_test.js"
        script.write_text(NODE_SCRIPT, encoding="utf-8")
        js = np.asarray(json.loads(subprocess.check_output(["node", str(script), str(cjs)], text=True)), dtype=np.float64)
    py = shape_features(reference_input()[None])[0]
    diff = np.abs(js-py)
    result = {"feature_count": int(len(py)), "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}
    print(json.dumps(result, indent=2))
    if len(js) != len(py) or diff.max() > 0.02:
        raise SystemExit("shape feature mismatch")


if __name__ == "__main__":
    main()
