#!/usr/bin/env node
/* Node benchmark for browser-side Start Detect feature extraction. */
const fs = require('fs');
const path = require('path');

function copyAsCjs(source) {
    const target = `/tmp/${path.basename(source, '.js')}.cjs`;
    fs.copyFileSync(source, target);
    return target;
}

function makeInput(width, height) {
    const data = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < width * height; i++) {
        const value = i % 256;
        data[i * 4] = value;
        data[i * 4 + 1] = value;
        data[i * 4 + 2] = value;
        data[i * 4 + 3] = 255;
    }
    return { data, width, height };
}

function benchOnce(fn, iterations) {
    for (let i = 0; i < Math.min(20, iterations); i++) fn();
    const start = process.hrtime.bigint();
    for (let i = 0; i < iterations; i++) fn();
    return Number(process.hrtime.bigint() - start) / 1000 / iterations;
}

function bench(label, fn, iterations) {
    const runs = [benchOnce(fn, iterations), benchOnce(fn, iterations), benchOnce(fn, iterations)];
    return { label, iterations, runs_microseconds_per_frame: runs, microseconds_per_frame: Math.min(...runs) };
}

const root = path.resolve(__dirname, '..', '..');
const ShapePredictor = require(copyAsCjs(path.join(root, 'start_detect', 'shape_logistic_predictor_browser.js')));
const HogPredictor = require(copyAsCjs(path.join(root, 'start_detect', 'hog_svm_predictor_browser.js')));
const shape = new ShapePredictor();
const hog = new HogPredictor();
const shapeInput = makeInput(400, 400);
const hogInput = makeInput(64, 64);
const results = [
    bench('normalized_shape_400x400_to_32_inclusive', () => shape.extractInvariantFeatures(shapeInput, false), 1000),
    bench('binary_shape_400x400_to_32_inclusive', () => shape.extractFeatures(shapeInput), 1000),
    bench('hog_64x64_feature_only_excludes_resize', () => hog.extractFeatures(hogInput), 500),
];
console.log(JSON.stringify({ note: 'Node.js approximation of browser CPU cost; HOG row excludes the canvas resize needed for a 400x400 ROI.', results }, null, 2));
