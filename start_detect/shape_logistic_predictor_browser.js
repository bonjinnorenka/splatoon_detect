class ShapeLogisticStartPredictor {
    constructor() {
        this.weights = null;
        this.bias = 0;
        this.scaler = null;
        this.recommendedProbabilityThreshold = 0.5;
        this.imageSize = 32;
        this.featureType = 'binary';
        this.classNames = ['not', 'start'];
    }

    async loadModel(filepath) {
        try {
            const response = await fetch(filepath);
            const modelData = await response.json();
            this.weights = modelData.weights;
            this.bias = modelData.bias;
            this.scaler = modelData.scaler;
            this.recommendedProbabilityThreshold = modelData.recommended_probability_threshold || 0.5;
            this.imageSize = modelData.image_size || 32;
            this.featureType = modelData.feature_type || 'binary';
            this.classNames = modelData.class_names || this.classNames;
            return true;
        } catch (error) {
            console.error('Shape logistic model load failed:', error);
            return false;
        }
    }

    // OpenCV INTER_LINEAR-style resize. Canvas drawImage smoothing is browser-dependent,
    // so keep the deployment preprocessing explicit and deterministic.
    resizeImageData(imageData, targetSize) {
        const width = imageData.width;
        const height = imageData.height;
        if (width === targetSize && height === targetSize) {
            return imageData;
        }
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        const resizedImageData = ctx.createImageData(targetSize, targetSize);
        const scaleX = width / targetSize;
        const scaleY = height / targetSize;
        for (let y = 0; y < targetSize; y++) {
            const srcY = (y + 0.5) * scaleY - 0.5;
            const y0 = Math.max(0, Math.floor(srcY));
            const y1 = Math.min(height - 1, y0 + 1);
            const weightY = Math.min(1, Math.max(0, srcY - y0));
            for (let x = 0; x < targetSize; x++) {
                const srcX = (x + 0.5) * scaleX - 0.5;
                const x0 = Math.max(0, Math.floor(srcX));
                const x1 = Math.min(width - 1, x0 + 1);
                const weightX = Math.min(1, Math.max(0, srcX - x0));
                for (let channel = 0; channel < 4; channel++) {
                    const topLeft = imageData.data[(y0 * width + x0) * 4 + channel];
                    const topRight = imageData.data[(y0 * width + x1) * 4 + channel];
                    const bottomLeft = imageData.data[(y1 * width + x0) * 4 + channel];
                    const bottomRight = imageData.data[(y1 * width + x1) * 4 + channel];
                    const top = topLeft * (1 - weightX) + topRight * weightX;
                    const bottom = bottomLeft * (1 - weightX) + bottomRight * weightX;
                    resizedImageData.data[(y * targetSize + x) * 4 + channel] = Math.round(top * (1 - weightY) + bottom * weightY);
                }
            }
        }
        return resizedImageData;
    }


    resizeImageDataToGray(imageData, targetSize) {
        const width = imageData.width;
        const height = imageData.height;
        if (width === targetSize && height === targetSize) {
            return this.imageDataToGray(imageData);
        }
        const output = new Float32Array(targetSize * targetSize);
        const scaleX = width / targetSize;
        const scaleY = height / targetSize;
        const grayAt = (x, y) => {
            const index = (y * width + x) * 4;
            return 0.299 * imageData.data[index] + 0.587 * imageData.data[index + 1] + 0.114 * imageData.data[index + 2];
        };
        for (let y = 0; y < targetSize; y++) {
            const srcY = (y + 0.5) * scaleY - 0.5;
            const y0 = Math.max(0, Math.floor(srcY));
            const y1 = Math.min(height - 1, y0 + 1);
            const weightY = Math.min(1, Math.max(0, srcY - y0));
            for (let x = 0; x < targetSize; x++) {
                const srcX = (x + 0.5) * scaleX - 0.5;
                const x0 = Math.max(0, Math.floor(srcX));
                const x1 = Math.min(width - 1, x0 + 1);
                const weightX = Math.min(1, Math.max(0, srcX - x0));
                const top = grayAt(x0, y0) * (1 - weightX) + grayAt(x1, y0) * weightX;
                const bottom = grayAt(x0, y1) * (1 - weightX) + grayAt(x1, y1) * weightX;
                output[y * targetSize + x] = Math.round(top * (1 - weightY) + bottom * weightY);
            }
        }
        return output;
    }

    imageDataToGray(imageData) {
        const pixels = imageData.data;
        const gray = new Float32Array(imageData.width * imageData.height);
        for (let i = 0, j = 0; i < pixels.length; i += 4, j++) {
            gray[j] = Math.round(0.299 * pixels[i] + 0.587 * pixels[i + 1] + 0.114 * pixels[i + 2]);
        }
        return gray;
    }


    quantileFromHistogram(histogram, count, q) {
        const position = (count - 1) * q;
        const lowerRank = Math.floor(position);
        const upperRank = Math.min(count - 1, lowerRank + 1);
        const weight = position - lowerRank;
        const valueAtRank = (rank) => {
            let cumulative = 0;
            for (let value = 0; value < histogram.length; value++) {
                cumulative += histogram[value];
                if (cumulative > rank) return value;
            }
            return histogram.length - 1;
        };
        const lower = valueAtRank(lowerRank);
        const upper = valueAtRank(upperRank);
        return lower * (1 - weight) + upper * weight;
    }

    extractInvariantFeatures(imageData, contrastMode) {
        const size = this.imageSize;
        const gray = this.resizeImageDataToGray(imageData, size);
        const count = size * size;
        const histogram = new Uint32Array(256);
        for (let i = 0; i < count; i++) histogram[gray[i]]++;
        const median = this.quantileFromHistogram(histogram, count, 0.5);
        const high = this.quantileFromHistogram(histogram, count, 0.95);
        const scale = Math.max(high - median, 10.0);
        let sum = 0;
        for (let i = 0; i < count; i++) sum += gray[i];
        const mean = sum / count;
        let varianceSum = 0;
        for (let i = 0; i < count; i++) varianceSum += (gray[i] - mean) * (gray[i] - mean);
        const std = Math.sqrt(varianceSum / count);

        const rowProfile = new Array(20).fill(0);
        const colProfile = new Array(20).fill(0);
        let centerExcessSum = 0;
        for (let y = 6; y < 26; y++) {
            for (let x = 6; x < 26; x++) {
                const excess = Math.min(1, Math.max(0, (gray[y * size + x] - median) / scale));
                centerExcessSum += excess;
                rowProfile[y - 6] += excess;
                colProfile[x - 6] += excess;
            }
        }
        for (let i = 0; i < 20; i++) {
            rowProfile[i] /= 20;
            colProfile[i] /= 20;
        }

        let edgeEnergySum = 0;
        const edgeScale = contrastMode ? 2.0 * scale : 100.0;
        for (let y = 1; y < size - 1; y++) {
            for (let x = 1; x < size - 1; x++) {
                const index = y * size + x;
                const gx = gray[index - 1] - gray[index + 1];
                const gy = gray[index - size] - gray[index + size];
                edgeEnergySum += Math.min(1, Math.sqrt(gx * gx + gy * gy) / edgeScale);
            }
        }
        const centerMean = centerExcessSum / 400;
        const edgeEnergy = edgeEnergySum / 900;
        const globalFeatures = contrastMode
            ? [
                mean / (median + scale + 1e-6),
                std / (scale + 1e-6),
                median / (median + scale + 1e-6),
                scale / (mean + 1e-6),
                centerMean,
                edgeEnergy
            ]
            : [
                mean / 255,
                std / 255,
                median / 255,
                scale / 255,
                centerMean,
                edgeEnergy
            ];
        return [...globalFeatures, ...rowProfile, ...colProfile];
    }

    extractFeatures(imageData) {
        const size = this.imageSize;
        const gray = this.resizeImageDataToGray(imageData, size);
        const count = size * size;
        let sum = 0;
        let min = 255;
        let max = 0;
        let darkCount = 0;
        let brightCount = 0;
        for (let i = 0; i < count; i++) {
            const value = gray[i];
            sum += value;
            if (value < min) min = value;
            if (value > max) max = value;
            if (value <= 24) darkCount++;
            if (value >= 200) brightCount++;
        }
        const mean = sum / count;
        let varianceSum = 0;
        for (let i = 0; i < count; i++) {
            varianceSum += (gray[i] - mean) * (gray[i] - mean);
        }
        const std = Math.sqrt(varianceSum / count);

        const rowProfile = new Array(20).fill(0);
        const colProfile = new Array(20).fill(0);
        let centerBrightCount = 0;
        for (let y = 6; y < 26; y++) {
            for (let x = 6; x < 26; x++) {
                if (gray[y * size + x] >= 200) {
                    centerBrightCount++;
                    rowProfile[y - 6]++;
                    colProfile[x - 6]++;
                }
            }
        }
        for (let i = 0; i < 20; i++) {
            rowProfile[i] /= 20;
            colProfile[i] /= 20;
        }

        let edgeCount = 0;
        for (let y = 1; y < size - 1; y++) {
            for (let x = 1; x < size - 1; x++) {
                const index = y * size + x;
                const gx = gray[index - 1] - gray[index + 1];
                const gy = gray[index - size] - gray[index + size];
                if (Math.sqrt(gx * gx + gy * gy) > 50) {
                    edgeCount++;
                }
            }
        }

        return [
            mean,
            std,
            darkCount / count,
            brightCount / count,
            centerBrightCount / 400,
            edgeCount / 900,
            ...rowProfile,
            ...colProfile
        ];
    }

    sigmoid(value) {
        const clipped = Math.max(-50, Math.min(50, value));
        return 1 / (1 + Math.exp(-clipped));
    }

    predict(imageData) {
        if (!this.weights || !this.scaler) {
            throw new Error('Shape logistic model is not loaded');
        }
        const features = this.featureType === 'normalized'
            ? this.extractInvariantFeatures(imageData, false)
            : this.featureType === 'contrast'
                ? this.extractInvariantFeatures(imageData, true)
                : this.extractFeatures(imageData);
        let z = this.bias;
        for (let i = 0; i < this.weights.length; i++) {
            const std = this.scaler.stds[i] === 0 ? 1 : this.scaler.stds[i];
            z += this.weights[i] * ((features[i] - this.scaler.means[i]) / std);
        }
        const startProbability = this.sigmoid(z);
        const prediction = startProbability >= this.recommendedProbabilityThreshold ? 1 : 0;
        const probability = prediction === 1 ? startProbability : 1 - startProbability;
        return {
            class: this.classNames[prediction],
            probability,
            startProbability,
            prediction,
            score: z
        };
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = ShapeLogisticStartPredictor;
}
