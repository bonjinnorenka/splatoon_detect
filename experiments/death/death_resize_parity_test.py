"""Numerically compare death_detection.js resize output with OpenCV INTER_LINEAR.

The browser file is copied to a temporary `.cjs` name because Node otherwise treats
this extensionless-package `.js` file as ESM and does not execute its CommonJS export.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/"death_detect"/"death_detection.js"

NODE_SCRIPT = r"""
global.document = {createElement: () => ({getContext: () => ({createImageData: (w, h) => ({data: new Uint8ClampedArray(w*h*4)})})})};
const Model = require(process.argv[2]);
const width = 173, height = 121;
const data = new Uint8ClampedArray(width*height*4);
let seed = 123456789;
for (let i=0;i<data.length;i++) { seed = (1664525*seed + 1013904223) >>> 0; data[i] = seed & 255; }
const model = new Model();
process.stdout.write(JSON.stringify(model.preprocessImage(data,width,height)));
"""


def opencv_reference(width=173, height=121):
    seed = 123456789
    data = np.empty(width*height*4, dtype=np.uint8)
    for i in range(len(data)):
        seed = (1664525*seed + 1013904223) & 0xffffffff
        data[i] = seed & 255
    rgba = data.reshape(height, width, 4)
    bgr = rgba[:, :, :3][:, :, ::-1]
    return cv2.cvtColor(cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cjs = tmp/"death_detection.cjs"
        cjs.write_text(SOURCE.read_text(), encoding="utf-8")
        script = tmp/"resize_test.js"
        script.write_text(NODE_SCRIPT, encoding="utf-8")
        output = subprocess.check_output(["node", str(script), str(cjs)], text=True)
    js = np.asarray(json.loads(output), dtype=np.uint8).reshape(64, 64, 3)
    reference = opencv_reference()
    diff = np.abs(reference.astype(np.int16)-js.astype(np.int16))
    result = {"max_abs_diff": int(diff.max()), "mean_abs_diff": float(diff.mean()),
              "exact_ratio": float((diff == 0).mean()), "within_one_ratio": float((diff <= 1).mean())}
    print(json.dumps(result, indent=2))
    if result["max_abs_diff"] > 1:
        raise SystemExit("JS resize differs from OpenCV INTER_LINEAR by more than rounding")


if __name__ == "__main__":
    main()
