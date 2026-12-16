class WeaponBrowserRecognizer {
    constructor() {
        this.session = null;
        this.metadata = null;
        this.isLoaded = false;
        this.hudCenters = { left: [0.294, 0.341, 0.388, 0.435], right: [0.565, 0.612, 0.659, 0.706] };
    }

    async load(modelUrl = './weapon_cnn/models/weapon_cnn.onnx', metadataUrl = './weapon_cnn/models/weapon_cnn.json') {
        if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web is not loaded');
        ort.env.wasm.numThreads = 1;
        this.metadata = await (await fetch(metadataUrl)).json();
        this.session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
        this.isLoaded = true;
        return true;
    }

    geometry(side, index) {
        return [this.hudCenters[side][index], 0.067, 0.052, 0.092];
    }

    cropRect(videoWidth, videoHeight, side, index) {
        const [cx, cy, width, height] = this.geometry(side, index);
        return {
            x1: Math.max(0, Math.round((cx - width / 2) * videoWidth)),
            y1: Math.max(0, Math.round((cy - height / 2) * videoHeight)),
            x2: Math.min(videoWidth, Math.round((cx + width / 2) * videoWidth)),
            y2: Math.min(videoHeight, Math.round((cy + height / 2) * videoHeight)),
        };
    }

    rgbAt(imageData, x, y) {
        const index = (y * imageData.width + x) * 4;
        return [imageData.data[index], imageData.data[index + 1], imageData.data[index + 2]];
    }

    pixelStride(imageData) {
        return imageData.channels === 3 ? 3 : 4;
    }

    boxResizeRgb(imageData, targetWidth, targetHeight) {
        const width = imageData.width;
        const height = imageData.height;
        const stride = this.pixelStride(imageData);
        const scaleX = width / targetWidth;
        const scaleY = height / targetHeight;
        const output = new Uint8ClampedArray(targetWidth * targetHeight * 3);
        const axis = (source, target) => {
            const scale = source / target;
            return Array.from({ length: target }, (_, o) => {
                const lo = o * scale;
                const hi = (o + 1) * scale;
                const entries = [];
                for (let i = Math.floor(lo); i < Math.ceil(hi); i++) {
                    const weight = Math.max(0, Math.min(hi, i + 1) - Math.max(lo, i));
                    if (weight > 0 && i >= 0 && i < source) entries.push([i, weight]);
                }
                return entries;
            });
        };
        const xs = axis(width, targetWidth);
        const ys = axis(height, targetHeight);
        const norm = scaleX * scaleY;
        for (let oy = 0; oy < targetHeight; oy++) {
            for (let ox = 0; ox < targetWidth; ox++) {
                let r = 0, g = 0, b = 0;
                for (const [sy, wy] of ys[oy]) {
                    for (const [sx, wx] of xs[ox]) {
                        const sourceIndex = (sy * width + sx) * stride;
                        const weight = wx * wy;
                        r += imageData.data[sourceIndex] * weight;
                        g += imageData.data[sourceIndex + 1] * weight;
                        b += imageData.data[sourceIndex + 2] * weight;
                    }
                }
                const outputIndex = (oy * targetWidth + ox) * 3;
                output[outputIndex] = Math.round(r / norm);
                output[outputIndex + 1] = Math.round(g / norm);
                output[outputIndex + 2] = Math.round(b / norm);
            }
        }
        return { data: output, width: targetWidth, height: targetHeight, channels: 3 };
    }

    linearAreaResizeRgb(imageData, targetWidth, targetHeight) {
        // OpenCV INTER_AREA's bilinear emulation used when either axis is enlarged.
        const width = imageData.width;
        const height = imageData.height;
        const scaleX = width / targetWidth;
        const scaleY = height / targetHeight;
        const invX = targetWidth / width;
        const invY = targetHeight / height;
        const mapping = (source, target, scale, inv) => Array.from({ length: target }, (_, d) => {
            let s = Math.floor(d * scale);
            let f = (d + 1) - (s + 1) * inv;
            f = f <= 0 ? 0 : f - Math.floor(f);
            if (s < 0) { s = 0; f = 0; }
            if (s >= source - 1) { s = Math.max(0, source - 1); f = 0; }
            return [s, f];
        });
        const xs = mapping(width, targetWidth, scaleX, invX);
        const ys = mapping(height, targetHeight, scaleY, invY);
        const output = new Uint8ClampedArray(targetWidth * targetHeight * 3);
        const stride = this.pixelStride(imageData);
        const pixel = (x, y, c) => imageData.data[(Math.min(height - 1, y) * width + Math.min(width - 1, x)) * stride + c];
        for (let oy = 0; oy < targetHeight; oy++) {
            const [sy, fy] = ys[oy];
            for (let ox = 0; ox < targetWidth; ox++) {
                const [sx, fx] = xs[ox];
                const outputIndex = (oy * targetWidth + ox) * 3;
                for (let c = 0; c < 3; c++) {
                    const top = pixel(sx, sy, c) * (1 - fx) + pixel(sx + 1, sy, c) * fx;
                    const bottom = pixel(sx, sy + 1, c) * (1 - fx) + pixel(sx + 1, sy + 1, c) * fx;
                    output[outputIndex + c] = Math.round(top * (1 - fy) + bottom * fy);
                }
            }
        }
        return { data: output, width: targetWidth, height: targetHeight, channels: 3 };
    }

    resizeAreaRgb(imageData, targetWidth, targetHeight) {
        if (imageData.width === targetWidth && imageData.height === targetHeight) {
            const data = new Uint8ClampedArray(targetWidth * targetHeight * 3);
            for (let i = 0, j = 0; i < imageData.data.length; i += 4, j += 3) {
                data[j] = imageData.data[i]; data[j + 1] = imageData.data[i + 1]; data[j + 2] = imageData.data[i + 2];
            }
            return { data, width: targetWidth, height: targetHeight, channels: 3 };
        }
        if (imageData.width / targetWidth >= 1 && imageData.height / targetHeight >= 1) {
            return this.boxResizeRgb(imageData, targetWidth, targetHeight);
        }
        return this.linearAreaResizeRgb(imageData, targetWidth, targetHeight);
    }

    canonicalCrop(imageData) {
        const scale = Math.min(134 / imageData.width, 108 / imageData.height);
        const newWidth = Math.max(1, Math.round(imageData.width * scale));
        const newHeight = Math.max(1, Math.round(imageData.height * scale));
        const resized = this.resizeAreaRgb(imageData, newWidth, newHeight);
        const canvas = new Uint8ClampedArray(134 * 108 * 3);
        const xOffset = Math.floor((134 - newWidth) / 2);
        const yOffset = Math.floor((108 - newHeight) / 2);
        for (let y = 0; y < newHeight; y++) {
            for (let x = 0; x < newWidth; x++) {
                const source = (y * newWidth + x) * 3;
                const target = ((y + yOffset) * 134 + x + xOffset) * 3;
                canvas[target] = resized.data[source];
                canvas[target + 1] = resized.data[source + 1];
                canvas[target + 2] = resized.data[source + 2];
            }
        }
        return { data: canvas, width: 134, height: 108, channels: 3 };
    }

    weaponRegion(imageData) {
        const canonical = this.canonicalCrop(imageData);
        const output = new Uint8ClampedArray(106 * 72 * 3);
        for (let y = 20; y < 92; y++) {
            for (let x = 14; x < 120; x++) {
                const source = (y * 134 + x) * 3;
                const target = ((y - 20) * 106 + x - 14) * 3;
                output[target] = canonical.data[source];
                output[target + 1] = canonical.data[source + 1];
                output[target + 2] = canonical.data[source + 2];
            }
        }
        return { data: output, width: 106, height: 72, channels: 3 };
    }

    rgbToHsv(r, g, b) {
        const max = Math.max(r, g, b);
        const min = Math.min(r, g, b);
        const diff = max - min;
        let h = 0;
        if (diff !== 0) {
            if (max === r) h = 60 * ((g - b) / diff);
            else if (max === g) h = 120 + 60 * ((b - r) / diff);
            else h = 240 + 60 * ((r - g) / diff);
        }
        if (h < 0) h += 360;
        return [Math.round(h / 2) % 180, max === 0 ? 0 : Math.round(255 * diff / max), max];
    }

    quality(imageData) {
        const canonical = this.canonicalCrop(imageData);
        let clippedCount = 0;
        const grays = [];
        for (let y = 28; y < 84; y++) {
            for (let x = 14; x < 120; x++) {
                const index = (y * 134 + x) * 3;
                const r = canonical.data[index], g = canonical.data[index + 1], b = canonical.data[index + 2];
                const [, s, v] = this.rgbToHsv(r, g, b);
                if (v >= 240 && s <= 32) clippedCount++;
                grays.push((r * 4899 + g * 9617 + b * 1868 + 8192) >> 14);
            }
        }
        grays.sort((a, b) => a - b);
        const percentile = q => grays[Math.min(grays.length - 1, Math.max(0, Math.ceil(q / 100 * grays.length) - 1))];
        const clipped = clippedCount / grays.length;
        const contrast = percentile(90) - percentile(10);
        const weight = Math.min(1, Math.max(0.02, (1 - clipped) ** 2 * Math.min(1, contrast / 80)));
        return { white_fraction: clipped, contrast, weight };
    }

    networkInput(imageData) {
        const region = this.weaponRegion(imageData);
        const resized = this.resizeAreaRgb(region, 96, 64);
        const input = new Float32Array(3 * 64 * 96);
        for (let y = 0; y < 64; y++) {
            for (let x = 0; x < 96; x++) {
                const source = (y * 96 + x) * 3;
                const target = y * 96 + x;
                input[target] = resized.data[source] / 255;
                input[64 * 96 + target] = resized.data[source + 1] / 255;
                input[2 * 64 * 96 + target] = resized.data[source + 2] / 255;
            }
        }
        return input;
    }

    softmax(logits) {
        const max = Math.max(...logits);
        const exps = Array.from(logits, value => Math.exp(value - max));
        const sum = exps.reduce((a, b) => a + b, 0);
        return exps.map(value => value / sum);
    }

    async predictBatch(imageDataList) {
        if (!this.isLoaded) throw new Error('weapon model is not loaded');
        const batch = imageDataList.length;
        const input = new Float32Array(batch * 3 * 64 * 96);
        imageDataList.forEach((imageData, index) => {
            input.set(this.networkInput(imageData), index * 3 * 64 * 96);
        });
        const tensor = new ort.Tensor('float32', input, [batch, 3, 64, 96]);
        const output = await this.session.run({ rgb: tensor });
        const logits = output.logits.data;
        return Array.from({ length: batch }, (_, index) => {
            const probabilities = this.softmax(logits.slice(index * 173, (index + 1) * 173));
            const ranked = probabilities.map((probability, classIndex) => ({
                weapon: this.metadata.classes[classIndex], probability, classIndex,
            })).sort((a, b) => b.probability - a.probability);
            return { probabilities, top: ranked[0], ranked: ranked.slice(0, 5) };
        });
    }

    aggregate(samples, slotCount = 8) {
        // samples are already ordered by capture time; use at most the first five frames.
        const used = samples.slice(0, 5);
        const aggregateProbabilities = Array.from({ length: slotCount }, (_, slot) => {
            const totalWeight = used.reduce((sum, sample) => sum + Math.max(0.02, sample.qualities[slot].weight), 0);
            const length = used[0].predictions[slot].probabilities.length;
            const probabilities = new Array(length).fill(0);
            for (const sample of used) {
                const weight = Math.max(0.02, sample.qualities[slot].weight);
                sample.predictions[slot].probabilities.forEach((probability, index) => {
                    probabilities[index] += probability * weight / totalWeight;
                });
            }
            const ranked = probabilities.map((probability, classIndex) => ({
                weapon: this.metadata.classes[classIndex], probability, classIndex,
            })).sort((a, b) => b.probability - a.probability);
            return { probabilities, top: ranked[0], ranked: ranked.slice(0, 5) };
        });
        return aggregateProbabilities;
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = WeaponBrowserRecognizer;
}
