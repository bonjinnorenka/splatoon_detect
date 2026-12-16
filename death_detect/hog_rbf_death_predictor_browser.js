class HogRbfDeathPredictor {
    constructor() {
        this.model = null;
        this.supportVectors = null;
        this.dualCoefficients = null;
        this.scalerMeans = null;
        this.scalerStds = null;
        this.isLoaded = false;
    }

    async loadModel(filepath = './death_detect/hog_rbf_death_model.json') {
        const response = await fetch(filepath);
        const model = await response.json();
        const slash = filepath.lastIndexOf('/');
        const binaryPath = (slash >= 0 ? filepath.slice(0, slash + 1) : '') + model.binary_file;
        const binary = await (await fetch(binaryPath)).arrayBuffer();
        const featureCount = model.feature_count;
        const supportCount = model.support_vector_count;
        const supportLength = featureCount * supportCount;
        const floats = new Float32Array(binary);
        this.supportVectors = floats.slice(0, supportLength);
        this.dualCoefficients = floats.slice(supportLength, supportLength + supportCount);
        this.scalerMeans = floats.slice(supportLength + supportCount, supportLength + supportCount + featureCount);
        this.scalerStds = floats.slice(supportLength + supportCount + featureCount, supportLength + supportCount + featureCount * 2);
        this.model = model;
        this.isLoaded = true;
        return true;
    }

    grayAt(imageData, x, y) {
        const index = (y * imageData.width + x) * 4;
        // OpenCV's 8-bit BGR2GRAY fixed-point coefficients, applied to RGB input.
        return (imageData.data[index] * 4899 + imageData.data[index + 1] * 9617 + imageData.data[index + 2] * 1868 + 8192) >> 14;
    }

    resizeGrayArea(imageData, targetWidth, targetHeight) {
        const width = imageData.width;
        const height = imageData.height;
        if (width === targetWidth && height === targetHeight) {
            const gray = new Float32Array(width * height);
            for (let y = 0; y < height; y++) {
                for (let x = 0; x < width; x++) gray[y * width + x] = this.grayAt(imageData, x, y);
            }
            return gray;
        }
        const scaleX = width / targetWidth;
        const scaleY = height / targetHeight;
        const xWeights = [];
        for (let ox = 0; ox < targetWidth; ox++) {
            const x0 = ox * scaleX;
            const x1 = (ox + 1) * scaleX;
            const entries = [];
            for (let x = Math.floor(x0); x < Math.ceil(x1); x++) {
                const weight = Math.max(0, Math.min(x1, x + 1) - Math.max(x0, x));
                if (weight > 0 && x >= 0 && x < width) entries.push([x, weight]);
            }
            xWeights.push(entries);
        }
        const yWeights = [];
        for (let oy = 0; oy < targetHeight; oy++) {
            const y0 = oy * scaleY;
            const y1 = (oy + 1) * scaleY;
            const entries = [];
            for (let y = Math.floor(y0); y < Math.ceil(y1); y++) {
                const weight = Math.max(0, Math.min(y1, y + 1) - Math.max(y0, y));
                if (weight > 0 && y >= 0 && y < height) entries.push([y, weight]);
            }
            yWeights.push(entries);
        }
        const output = new Float32Array(targetWidth * targetHeight);
        const norm = scaleX * scaleY;
        for (let oy = 0; oy < targetHeight; oy++) {
            for (let ox = 0; ox < targetWidth; ox++) {
                let sum = 0;
                for (const [sy, wy] of yWeights[oy]) {
                    for (const [sx, wx] of xWeights[ox]) {
                        sum += this.grayAt(imageData, sx, sy) * wx * wy;
                    }
                }
                output[oy * targetWidth + ox] = Math.round(sum / norm);
            }
        }
        return output;
    }

    extractHOG(imageData) {
        const size = this.model?.image_size || 64;
        const gray = this.resizeGrayArea(imageData, size, size);
        const nbins = 9;
        const sqrtLut = new Float32Array(256);
        for (let i = 0; i < 256; i++) sqrtLut[i] = Math.sqrt(i);
        const pixelCount = size * size;
        const grad0 = new Float32Array(pixelCount);
        const grad1 = new Float32Array(pixelCount);
        const bin0 = new Uint8Array(pixelCount);
        const bin1 = new Uint8Array(pixelCount);
        const angleScale = nbins / Math.PI;
        for (let y = 0; y < size; y++) {
            const ym = y === 0 ? 1 : y - 1;
            const yp = y === size - 1 ? size - 2 : y + 1;
            for (let x = 0; x < size; x++) {
                const xm = x === 0 ? 1 : x - 1;
                const xp = x === size - 1 ? size - 2 : x + 1;
                const dx = sqrtLut[gray[y * size + xp]] - sqrtLut[gray[y * size + xm]];
                const dy = sqrtLut[gray[yp * size + x]] - sqrtLut[gray[ym * size + x]];
                const magnitude = Math.sqrt(dx * dx + dy * dy);
                const ax = Math.abs(dx);
                const ay = Math.abs(dy);
                let angleDegrees;
                if (ax >= ay) {
                    const c = ay / (ax + 2.220446049250313e-16);
                    const c2 = c * c;
                    angleDegrees = (((-2.5397245532480937 * c2 + 8.914000133129813) * c2 - 18.66744610461362) * c2 + 57.283623713809675) * c;
                } else {
                    const c = ax / (ay + 2.220446049250313e-16);
                    const c2 = c * c;
                    angleDegrees = 90 - (((-2.5397245532480937 * c2 + 8.914000133129813) * c2 - 18.66744610461362) * c2 + 57.283623713809675) * c;
                }
                if (dx < 0) angleDegrees = 180 - angleDegrees;
                if (dy < 0) angleDegrees = 360 - angleDegrees;
                const angle = angleDegrees * Math.PI / 180;
                let binPosition = angle * angleScale - 0.5;
                let lower = Math.floor(binPosition);
                const fraction = binPosition - lower;
                if (lower < 0) lower += nbins;
                else if (lower >= nbins) lower -= nbins;
                const index = y * size + x;
                grad0[index] = magnitude * (1 - fraction);
                grad1[index] = magnitude * fraction;
                bin0[index] = lower;
                bin1[index] = (lower + 1) % nbins;
            }
        }

        const features = new Float32Array(1764);
        const cellsPerBlock = 2;
        const cellSize = 8;
        const blockSize = 16;
        const blocksPerSide = 7;
        const gaussianScale = 1 / (4 * 4 * 2);
        for (let blockX = 0; blockX < blocksPerSide; blockX++) {
            for (let blockY = 0; blockY < blocksPerSide; blockY++) {
                const hist = new Float32Array(cellsPerBlock * cellsPerBlock * nbins);
                const originX = blockX * 8;
                const originY = blockY * 8;
                for (let j = 0; j < blockSize; j++) {
                    for (let i = 0; i < blockSize; i++) {
                        const cellX = (j + 0.5) / cellSize - 0.5;
                        const cellY = (i + 0.5) / cellSize - 0.5;
                        const cx0 = Math.floor(cellX);
                        const cy0 = Math.floor(cellY);
                        const fx = cellX - cx0;
                        const fy = cellY - cy0;
                        const gaussian = Math.exp(-((i - 8) * (i - 8) + (j - 8) * (j - 8)) * gaussianScale);
                        const index = (originY + i) * size + originX + j;
                        const entries = [
                            [cx0, cy0, (1 - fx) * (1 - fy)],
                            [cx0 + 1, cy0, fx * (1 - fy)],
                            [cx0, cy0 + 1, (1 - fx) * fy],
                            [cx0 + 1, cy0 + 1, fx * fy],
                        ];
                        for (const [cx, cy, spatialWeight] of entries) {
                            if (cx < 0 || cx >= cellsPerBlock || cy < 0 || cy >= cellsPerBlock || spatialWeight <= 0) continue;
                            const histBase = (cx * cellsPerBlock + cy) * nbins;
                            const weight = gaussian * spatialWeight;
                            hist[histBase + bin0[index]] += grad0[index] * weight;
                            hist[histBase + bin1[index]] += grad1[index] * weight;
                        }
                    }
                }

                let sumSquares = 0;
                for (const value of hist) sumSquares += value * value;
                const firstScale = 1 / (Math.sqrt(sumSquares) + 0.1);
                sumSquares = 0;
                for (let i = 0; i < hist.length; i++) {
                    hist[i] = Math.min(hist[i] * firstScale, 0.2);
                    sumSquares += hist[i] * hist[i];
                }
                const secondScale = 1 / (Math.sqrt(sumSquares) + 1e-3);
                const outputBase = (blockX * blocksPerSide + blockY) * hist.length;
                for (let i = 0; i < hist.length; i++) features[outputBase + i] = hist[i] * secondScale;
            }
        }
        return features;
    }

    decisionScore(imageData) {
        if (!this.isLoaded) throw new Error('HOG+RBF death model is not loaded');
        const features = this.extractHOG(imageData);
        const scaled = new Float32Array(features.length);
        for (let i = 0; i < features.length; i++) {
            scaled[i] = (features[i] - this.scalerMeans[i]) / this.scalerStds[i];
        }
        let score = this.model.intercept;
        const featureCount = this.model.feature_count;
        for (let s = 0; s < this.model.support_vector_count; s++) {
            let distance = 0;
            const offset = s * featureCount;
            for (let i = 0; i < featureCount; i++) {
                const diff = scaled[i] - this.supportVectors[offset + i];
                distance += diff * diff;
            }
            score += this.dualCoefficients[s] * Math.exp(-this.model.gamma * distance);
        }
        return score;
    }


    async predictFromFile(file) {
        const url = URL.createObjectURL(file);
        try {
            const image = await new Promise((resolve, reject) => {
                const element = new Image();
                element.onload = () => resolve(element);
                element.onerror = () => reject(new Error('画像を読み込めません'));
                element.src = url;
            });
            const canvas = document.createElement('canvas');
            canvas.width = image.naturalWidth;
            canvas.height = image.naturalHeight;
            const context = canvas.getContext('2d', { willReadFrequently: true });
            context.drawImage(image, 0, 0);
            return this.predict(context.getImageData(0, 0, canvas.width, canvas.height));
        } finally {
            URL.revokeObjectURL(url);
        }
    }

    predict(imageData) {        const score = this.decisionScore(imageData);
        const prediction = score >= this.model.threshold ? 1 : 0;
        return {
            prediction,
            score,
            confidence: prediction ? score : -score,
            label: prediction ? 'Death' : 'Not Death',
        };
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = HogRbfDeathPredictor;
}
