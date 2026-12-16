const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

function loadCameraDetectionApp() {
    const html = fs.readFileSync(path.join(__dirname, '..', 'camera-app.html'), 'utf8');
    const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(match => match[1]);
    const source = scripts.find(script => script.includes('class CameraDetectionApp'));
    assert.ok(source, 'CameraDetectionApp script not found');
    const context = {
        document: { addEventListener() {} },
        console,
        URLSearchParams,
    };
    vm.createContext(context);
    vm.runInContext(`${source}\nthis.CameraDetectionApp = CameraDetectionApp;`, context);
    return context.CameraDetectionApp;
}

function deferred() {
    let resolve;
    let reject;
    const promise = new Promise((resolvePromise, rejectPromise) => {
        resolve = resolvePromise;
        reject = rejectPromise;
    });
    return { promise, resolve, reject };
}

function makeCapture(app) {
    return {
        generation: ++app.weaponCaptureGeneration,
        inflight: false,
        phase: 'capturing',
        startTime: 0,
        captureBaseTime: 0,
        nextTime: 0,
        samples: [],
    };
}

function makeApp(predictBatch) {
    const CameraDetectionApp = loadCameraDetectionApp();
    const app = Object.create(CameraDetectionApp.prototype);
    app.weaponCaptureGeneration = 0;
    app.weaponCapture = null;
    app.weaponCaptureFrames = 5;
    app.weaponCaptureIntervalMs = 1000;
    app.weaponHudTimeoutMs = 25000;
    app.weaponResults = null;
    app.weaponStatus = { textContent: '' };
    app.video = { videoWidth: 1920, videoHeight: 1080 };
    app.weaponWorkCanvas = null;
    app.cropVideoRegion = () => ({ width: 1, height: 1, data: new Uint8ClampedArray(4) });
    app.renderedResults = [];
    app.renderWeaponResults = results => app.renderedResults.push(results);
    app.debugLogs = [];
    app.debugLog = message => app.debugLogs.push(message);
    app.weaponRecognizer = {
        isLoaded: true,
        cropRect: () => ({ x1: 0, y1: 0, x2: 1, y2: 1 }),
        quality: () => ({ weight: 1 }),
        predictBatch,
        aggregate: samples => samples.map((_sample, index) => ({
            top: { weapon: `weapon-${index}`, probability: 1 },
        })),
    };
    return app;
}

test('推論中に新しいcaptureへ置き換わっても古い成功結果は破棄される', async () => {
    const inference = deferred();
    const app = makeApp(() => inference.promise);
    const oldCapture = makeCapture(app);
    app.weaponCapture = oldCapture;

    const pending = app.updateWeaponCapture(0);
    assert.equal(oldCapture.inflight, true);

    const newCapture = makeCapture(app);
    app.weaponCapture = newCapture;
    inference.resolve(['old-prediction']);
    await pending;

    assert.equal(newCapture.samples.length, 0);
    assert.strictEqual(app.weaponCapture, newCapture);
    assert.equal(app.weaponResults, null);
    assert.equal(app.renderedResults.length, 0);
    assert.equal(oldCapture.inflight, false);
    assert.equal(newCapture.inflight, false);
    assert.ok(app.debugLogs.some(message => message.includes('古い武器推論結果を破棄')));
});

test('推論中に検出停止でcaptureが消えても停止後状態を変更しない', async () => {
    const inference = deferred();
    const app = makeApp(() => inference.promise);
    const oldCapture = makeCapture(app);
    app.weaponCapture = oldCapture;

    const pending = app.updateWeaponCapture(0);
    app.weaponCaptureGeneration++;
    app.weaponCapture = null;
    inference.resolve(['stopped-prediction']);
    await pending;

    assert.equal(app.weaponCapture, null);
    assert.equal(app.weaponResults, null);
    assert.equal(app.renderedResults.length, 0);
    assert.equal(oldCapture.inflight, false);
    assert.ok(app.debugLogs.some(message => message.includes('古い武器推論結果を破棄')));
});

test('古い推論の失敗は新しいcaptureやinflight状態を消さない', async () => {
    const inference = deferred();
    const app = makeApp(() => inference.promise);
    const oldCapture = makeCapture(app);
    app.weaponCapture = oldCapture;

    const pending = app.updateWeaponCapture(0);
    const newCapture = makeCapture(app);
    newCapture.inflight = true;
    app.weaponCapture = newCapture;
    inference.reject(new Error('old inference failed'));
    await pending;

    assert.strictEqual(app.weaponCapture, newCapture);
    assert.equal(newCapture.inflight, true);
    assert.equal(oldCapture.inflight, false);
    assert.ok(app.debugLogs.some(message => message.includes('古い武器推論エラーを破棄')));
    assert.ok(!app.debugLogs.some(message => message.includes('武器認識エラー: old inference failed')));
});

test('現在の推論失敗だけはcaptureを中断してエラーを記録する', async () => {
    const inference = deferred();
    const app = makeApp(() => inference.promise);
    const capture = makeCapture(app);
    app.weaponCapture = capture;

    const pending = app.updateWeaponCapture(0);
    inference.reject(new Error('current inference failed'));
    await pending;

    assert.equal(app.weaponCapture, null);
    assert.equal(capture.inflight, false);
    assert.ok(app.debugLogs.some(message => message.includes('武器認識エラー: current inference failed')));
});

test('現在のcaptureの最終推論は従来通り集約してUIへ反映する', async () => {
    const inference = deferred();
    const app = makeApp(() => inference.promise);
    const capture = makeCapture(app);
    capture.samples = [0, 1, 2, 3].map(index => ({ index }));
    app.weaponCapture = capture;

    const pending = app.updateWeaponCapture(0);
    inference.resolve(['current-prediction']);
    await pending;

    assert.equal(app.weaponCapture, null);
    assert.equal(capture.inflight, false);
    assert.ok(Array.isArray(app.weaponResults));
    assert.equal(app.weaponResults.length, 5);
    assert.equal(app.renderedResults.length, 1);
    assert.strictEqual(app.renderedResults[0], app.weaponResults);
    assert.equal(app.weaponStatus.textContent, '武器認識完了（次の試合開始まで保持）');
});

test('performDetectionは武器CNN推論の完了を待たずStart/Death検査へ戻る', async () => {
    const inference = deferred();
    const app = makeApp(() => inference.promise);
    const capture = makeCapture(app);
    app.weaponCapture = capture;
    const events = [];
    app.checkStartDetection = async () => events.push('start');
    app.checkDeathDetection = async () => events.push('death');
    app.drawCropPreview = () => {};

    const detection = app.performDetection();
    const outcome = await Promise.race([
        detection.then(() => 'finished'),
        new Promise(resolve => setTimeout(() => resolve('blocked'), 100)),
    ]);

    assert.equal(outcome, 'finished');
    assert.deepEqual(events, ['start', 'death']);
    assert.equal(capture.inflight, true);
    inference.resolve(['unblock']);
    await detection;
    await Promise.resolve();
});

test('検出停止は進行中captureの表示を中断状態へ整理する', () => {
    const app = makeApp(() => new Promise(() => {}));
    const capture = makeCapture(app);
    app.weaponCapture = capture;
    app.isDetecting = true;
    app.startBtn = { disabled: true };
    app.stopBtn = { disabled: false };
    app.detectionInterval = null;
    app.updateStatus = () => {};

    app.stopDetection();

    assert.equal(app.weaponCapture, null);
    assert.equal(app.weaponStatus.textContent, '武器認識を中断しました');
    assert.equal(app.weaponCaptureGeneration, capture.generation + 1);
});
