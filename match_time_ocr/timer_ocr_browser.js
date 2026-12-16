class TimerOCRBrowser {
    constructor() {
        this.templates = null;
        this.isLoaded = false;
        this.minDigitScore = 0.70;
        this.targetWidth = 28;
        this.targetHeight = 42;
        this.timeTextRoi = [0.470, 0.048, 0.535, 0.095];
        this.digitSlots = [
            [0.08, 0.02, 0.32, 0.98],
            [0.42, 0.02, 0.66, 0.98],
            [0.61, 0.02, 0.88, 0.98],
        ];
    }

    async loadTemplates(basePath = './match_time_ocr/templates/digits/') {
        const entries = await Promise.all('0123456789'.split('').map(async digit => {
            const image = await this.loadImage(basePath + digit + '.png');
            const canvas = document.createElement('canvas');
            canvas.width = this.targetWidth;
            canvas.height = this.targetHeight;
            const context = canvas.getContext('2d', { willReadFrequently: true });
            context.drawImage(image, 0, 0, this.targetWidth, this.targetHeight);
            const data = context.getImageData(0, 0, this.targetWidth, this.targetHeight).data;
            const glyph = new Float32Array(this.targetWidth * this.targetHeight);
            for (let i = 0, j = 0; i < data.length; i += 4, j++) {
                glyph[j] = ((data[i] * 4899 + data[i + 1] * 9617 + data[i + 2] * 1868 + 8192) >> 14) / 255;
            }
            return [digit, { data: glyph, norm: Math.hypot(...glyph) }];
        }));
        this.templates = new Map(entries);
        this.isLoaded = true;
        return true;
    }

    loadImage(src) {
        return new Promise((resolve, reject) => {
            const image = new Image();
            image.onload = () => resolve(image);
            image.onerror = () => reject(new Error('template image load failed: ' + src));
            image.src = src;
        });
    }

    scaledRect(width, height, relRect) {
        const [x1, y1, x2, y2] = relRect;
        const left = Math.max(0, Math.min(width - 1, Math.round(width * x1)));
        const top = Math.max(0, Math.min(height - 1, Math.round(height * y1)));
        const right = Math.max(left + 1, Math.min(width, Math.round(width * x2)));
        const bottom = Math.max(top + 1, Math.min(height, Math.round(height * y2)));
        return [left, top, right, bottom];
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

    makeTimerTextMask(imageData) {
        const width = imageData.width;
        const height = imageData.height;
        const mask = new Uint8Array(width * height);
        for (let i = 0, p = 0; i < imageData.data.length; i += 4, p++) {
            const [h, s, v] = this.rgbToHsv(imageData.data[i], imageData.data[i + 1], imageData.data[i + 2]);
            mask[p] = (v >= 135 && s <= 115) || (v >= 120 && s >= 45 && h >= 15 && h <= 45) ? 1 : 0;
        }
        return this.morphOpen(mask, width, height);
    }

    morphOpen(mask, width, height) {
        const eroded = new Uint8Array(mask.length);
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                let value = 1;
                for (let dy = 0; dy < 2 && value; dy++) {
                    for (let dx = 0; dx < 2 && value; dx++) {
                        const xx = x + dx;
                        const yy = y + dy;
                        if (xx >= width || yy >= height || !mask[yy * width + xx]) value = 0;
                    }
                }
                eroded[y * width + x] = value;
            }
        }
        const opened = new Uint8Array(mask.length);
        for (let y = 0; y < height; y++) {
            for (let x = 0; x < width; x++) {
                let value = 0;
                for (let dy = -1; dy <= 0 && !value; dy++) {
                    for (let dx = -1; dx <= 0 && !value; dx++) {
                        const xx = x + dx;
                        const yy = y + dy;
                        if (xx >= 0 && yy >= 0 && eroded[yy * width + xx]) value = 1;
                    }
                }
                opened[y * width + x] = value;
            }
        }
        return opened;
    }

    connectedComponents(mask, width, height) {
        const labels = new Int32Array(mask.length);
        const blobs = [];
        const stack = [];
        let label = 0;
        for (let start = 0; start < mask.length; start++) {
            if (!mask[start] || labels[start]) continue;
            label++;
            let area = 0;
            let minX = width, minY = height, maxX = -1, maxY = -1;
            stack.length = 0;
            stack.push(start);
            labels[start] = label;
            while (stack.length) {
                const index = stack.pop();
                const x = index % width;
                const y = Math.floor(index / width);
                area++;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
                for (let dy = -1; dy <= 1; dy++) {
                    for (let dx = -1; dx <= 1; dx++) {
                        if (!dx && !dy) continue;
                        const xx = x + dx;
                        const yy = y + dy;
                        if (xx < 0 || xx >= width || yy < 0 || yy >= height) continue;
                        const next = yy * width + xx;
                        if (mask[next] && !labels[next]) {
                            labels[next] = label;
                            stack.push(next);
                        }
                    }
                }
            }
            blobs.push({ x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1, area });
        }
        return blobs;
    }

    extractDigitBlobs(mask, width, height) {
        return this.connectedComponents(mask, width, height).filter(blob => {
            if (blob.area < 35) return false;
            if (blob.h < Math.max(16, Math.floor(height * 0.35))) return false;
            if (blob.y <= 2 && blob.h < Math.floor(height * 0.70)) return false;
            if (blob.w < 4 || blob.w > Math.floor(width * 0.38)) return false;
            if (blob.h > Math.floor(height * 0.95)) return false;
            if (blob.y > Math.floor(height * 0.72)) return false;
            return true;
        }).sort((a, b) => a.x - b.x);
    }

    resizeBinary(source, sourceWidth, sourceHeight, targetWidth, targetHeight) {
        const output = new Float32Array(targetWidth * targetHeight);
        const scaleX = sourceWidth / targetWidth;
        const scaleY = sourceHeight / targetHeight;
        for (let y = 0; y < targetHeight; y++) {
            const fy = (y + 0.5) * scaleY - 0.5;
            const y0 = Math.max(0, Math.floor(fy));
            const y1 = Math.min(sourceHeight - 1, y0 + 1);
            const wy = Math.max(0, Math.min(1, fy - y0));
            for (let x = 0; x < targetWidth; x++) {
                const fx = (x + 0.5) * scaleX - 0.5;
                const x0 = Math.max(0, Math.floor(fx));
                const x1 = Math.min(sourceWidth - 1, x0 + 1);
                const wx = Math.max(0, Math.min(1, fx - x0));
                const top = source[y0 * sourceWidth + x0] * (1 - wx) + source[y0 * sourceWidth + x1] * wx;
                const bottom = source[y1 * sourceWidth + x0] * (1 - wx) + source[y1 * sourceWidth + x1] * wx;
                output[y * targetWidth + x] = top * (1 - wy) + bottom * wy;
            }
        }
        return output;
    }

    normalizeGlyph(mask, width, height, blob) {
        const pad = 2;
        const x1 = Math.max(0, blob.x - pad);
        const y1 = Math.max(0, blob.y - pad);
        const x2 = Math.min(width, blob.x + blob.w + pad);
        const y2 = Math.min(height, blob.y + blob.h + pad);
        const glyphWidth = x2 - x1;
        const glyphHeight = y2 - y1;
        if (glyphWidth <= 0 || glyphHeight <= 0) return new Float32Array(this.targetWidth * this.targetHeight);
        const glyph = new Float32Array(glyphWidth * glyphHeight);
        for (let y = 0; y < glyphHeight; y++) {
            for (let x = 0; x < glyphWidth; x++) {
                glyph[y * glyphWidth + x] = mask[(y1 + y) * width + x1 + x];
            }
        }
        const scale = Math.min((this.targetWidth - 4) / glyphWidth, (this.targetHeight - 4) / glyphHeight);
        const resizedWidth = Math.max(1, Math.round(glyphWidth * scale));
        const resizedHeight = Math.max(1, Math.round(glyphHeight * scale));
        const resized = this.resizeBinary(glyph, glyphWidth, glyphHeight, resizedWidth, resizedHeight);
        const output = new Float32Array(this.targetWidth * this.targetHeight);
        const left = Math.floor((this.targetWidth - resizedWidth) / 2);
        const top = Math.floor((this.targetHeight - resizedHeight) / 2);
        for (let y = 0; y < resizedHeight; y++) {
            for (let x = 0; x < resizedWidth; x++) {
                output[(top + y) * this.targetWidth + left + x] = resized[y * resizedWidth + x];
            }
        }
        return output;
    }

    normalizeSlotGlyph(mask, width, height, relRect) {
        const [x1, y1, x2, y2] = this.scaledRect(width, height, relRect);
        let count = 0;
        let left = width, top = height, right = -1, bottom = -1;
        for (let y = y1; y < y2; y++) {
            for (let x = x1; x < x2; x++) {
                if (!mask[y * width + x]) continue;
                count++;
                if (x < left) left = x;
                if (x > right) right = x;
                if (y < top) top = y;
                if (y > bottom) bottom = y;
            }
        }
        if (count < 35) return null;
        return this.normalizeGlyph(mask, width, height, { x: left, y: top, w: right - left + 1, h: bottom - top + 1, area: count });
    }

    classifyDigit(glyph) {
        const glyphNorm = Math.hypot(...glyph);
        if (!glyphNorm) return ['', 0];
        let bestDigit = '';
        let bestScore = -1;
        for (const [digit, template] of this.templates) {
            let dot = 0;
            for (let i = 0; i < glyph.length; i++) dot += glyph[i] * template.data[i];
            const score = template.norm ? dot / (glyphNorm * template.norm) : 0;
            if (score > bestScore) {
                bestDigit = digit;
                bestScore = score;
            }
        }
        return [bestDigit, bestScore];
    }

    readDigitGlyphs(glyphs) {
        if (glyphs.length !== 3) return null;
        const classified = glyphs.map(glyph => this.classifyDigit(glyph));
        const digits = classified.map(([digit]) => digit);
        const scores = classified.map(([, score]) => score);
        if (!digits.every(Boolean) || Math.min(...scores) < this.minDigitScore) return null;
        if (Number(digits[1]) > 5) return null;
        const seconds = Number(digits[0]) * 60 + Number(digits[1]) * 10 + Number(digits[2]);
        return {
            kind: 'time',
            text: `${digits[0]}:${digits[1]}${digits[2]}`,
            seconds,
            confidence: Math.min(...scores),
        };
    }

    read(imageData) {
        if (!this.isLoaded) throw new Error('timer OCR templates are not loaded');
        const mask = this.makeTimerTextMask(imageData);
        const blobs = this.extractDigitBlobs(mask, imageData.width, imageData.height);
        const glyphs = blobs.map(blob => this.normalizeGlyph(mask, imageData.width, imageData.height, blob));
        let reading = this.readDigitGlyphs(glyphs);
        if (reading) return reading;
        const slotGlyphs = [];
        for (const slot of this.digitSlots) {
            const glyph = this.normalizeSlotGlyph(mask, imageData.width, imageData.height, slot);
            if (!glyph) return null;
            slotGlyphs.push(glyph);
        }
        reading = this.readDigitGlyphs(slotGlyphs);
        return reading && reading.confidence >= Math.max(this.minDigitScore, 0.82) ? reading : null;
    }

    cropRect(videoWidth, videoHeight) {
        const [x1, y1, x2, y2] = this.scaledRect(videoWidth, videoHeight, this.timeTextRoi);
        return { x1, y1, x2, y2 };
    }

    isOpeningReading(reading) {
        return Boolean(reading && reading.kind === 'time' && ((reading.seconds >= 295 && reading.seconds <= 300) || (reading.seconds >= 175 && reading.seconds <= 180)));
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = TimerOCRBrowser;
}
