# Start Detect 精度・信頼性改善実験レポート

## 結論

推奨実装は、**正規化shape特徴量46次元 + 線形logistic regression + joint capture augmentation + edge-triggered state machine**です。

- モデル: 32×32化した開始ROIについて、画像ごとのmedian/95%分位点で正規化した輝度超過量の行・列プロファイル等46次元を使う線形logistic regression
- 学習: positive/negativeの両方へ shift/scale/dark/bright を適用するjoint augmentation（`shift2, shift4, scale90, scale110, dark, bright`）
- 判定: positive probability threshold **0.35**（全stressでイベント誤検出・未検出・重複0だった範囲0.30–0.40の中間）
- イベント化: 100ms周期で **2回連続positiveで開始イベント発火**、**3回連続negativeで解除**、固定cooldownなし
- ブラウザ実装: `shape_logistic_predictor_browser.js`、`shape_logistic_model.json`、camera appの既定は `startDetector=shape-logistic`

2本の録画を使ったcross-video評価では、cleanおよび10種類の合成stress条件のすべてで、strictイベント評価の **誤検出0、未検出0、重複0** でした。ただし録画が2本だけで、threshold選択も同じcross-video評価系で行っているため、完全に独立したtest setでの保証ではありません。

## 現行実装の問題

1. **固定120秒cooldownが実イベントを落とす**
   - `camera-app.html` は開始検出後120秒間は開始検出自体をスキップしていました。
   - `output_2` の32イベント中、直前イベントから120秒未満のものが4件あり、実際にproduction相当シミュレーションでは4件未検出でした。
2. **10回連続positiveは遅延が大きい**
   - 100ms周期なので、理論上は連続確認だけで約1秒必要です。
3. **学習時とブラウザ推論で特徴量が不一致**
   - Python側はCanny edge density、browser側は簡易gradient edge densityでした。
   - 同一モデルでもbrowser実装相当の方がfalse positive frameが多くなりました。
4. **固定1920×1080前提のROI**
   - 他解像度ではcrop位置・サイズがずれていました。
5. **フルフレームcopyの処理負荷**
   - 100msごとに1920×1080全体をcanvasへcopyしてから小さいROIを読んでいました。

## データと評価方法

- 画像: `start_detect/data`、16,671行（negative 16,532、positive 139）
- 録画:
  - `output`: 10イベント、ガチアサリ
  - `output_2`: 32イベント、ナワバリ/ガチホコ/ガチエリア
- positiveイベント長は多くが2–4 sampleです。
- frame番号は約0.5秒ごとのsample indexとして扱いました。negative画像は類似frame除去済みで欠損があるため、timeline再構成では直近の観測行へ割り当て、同距離では後続行を優先します。
- 評価は observed-frame metrics と、再構成timeline上のイベントmetricsを併用しました。
- リーク対策として、random分割ではなく **片方の録画で学習し、もう片方の録画で評価** するcross-video評価を使いました。
- strictイベント評価では、検出が正解イベントframe範囲に重ならないものをfalse positive、正解イベントに重なる検出がないものをmiss、2回目以降をduplicateとしました。
- データが0.5秒間隔なので、browser実装の100ms単位の細かい遅延差は直接検証できません。100ms動作の0.2秒確認は理論値・設計値です。
- 録画が2本だけなので、cross-videoはrandom分割より強いものの、完全なuntouched testではありません。threshold 0.35もこの評価系内で選ばれた動作点です。

## Baseline

現行browser defaultはshipped logistic + 10回連続 + 120秒cooldownです。camera appのfallback confidence thresholdは0.9なので、positive probability 0.9をproduction相当の effective thresholdとして再評価しました。

| 条件 | video | event Precision | event Recall | FP | Miss | Dup |
|---|---:|---:|---:|---:|---:|---:|
| clean, production相当 | output | 1.000 | 1.000 | 0 | 0 | 0 |
| clean, production相当 | output_2 | 0.966 | 0.875 | 1 | 4 | 0 |
| dark stress, production相当 | output | 0.000 | 0.000 | 0 | 10 | 0 |
| dark stress, production相当 | output_2 | 0.000 | 0.000 | 0 | 32 | 0 |
| combined stress, production相当 | output | 0.000 | 0.000 | 0 | 10 | 0 |
| combined stress, production相当 | output_2 | 0.000 | 0.000 | 0 | 32 | 0 |

`output_2` のclean miss 4件は、cooldownを外したedge-trigger評価では消えました。つまり少なくともこの4件はモデル精度ではなく固定cooldown由来です。

## 実験サマリ

| 実験 | 結果 | 採用 |
|---|---|---|
| shipped logistic（Canny相当） | frame指標は高いが、browserとの前処理差がある | 不採用 |
| shipped logistic（browser相当） | false positive frameが増える。学習/推論不一致を確認 | 不採用 |
| pixel32 logistic | output→output_2で未検出が多く、rule shapeを覚える傾向 | 不採用 |
| HOG linear SVM | output→output_2でframe Recall 0.452。高精度だが未知ruleへの汎化が弱い | 不採用 |
| binary shape logistic | clean cross-videoイベントは両方向perfect。一方でdark/combinedでほぼ検出できない | 不採用 |
| positive-only augmentation | stress Recallは改善するがclean/stressでfalse positiveイベントが増える | 不採用 |
| joint binary augmentation | positive-onlyより改善するが、binary threshold特徴の輝度依存が残る | 不採用 |
| normalized shape, unaugmented | dark耐性が大きく改善。threshold 0.3でcombinedは解消するがshift4で1件miss | 不採用 |
| contrast-only shape | 理論上は輝度倍率不変だが、normalized shapeに対する明確な上積みなし | 不採用 |
| normalized shape + joint capture + shift4 | clean/全stressでイベント誤検出・未検出・重複すべて0 | **採用** |
| randomized composite augmentation | さらなる頑健化を狙ったが、shift4 joint augmentationに対する追加効果なし | 不採用 |

## 最終候補のcross-video結果

モデルは normalized shape logistic + joint capture augmentation（shift2/shift4/scale90/scale110/dark/brightをpositive・negative両方へ適用）、threshold 0.35、edge enter2/exit3です。

| 条件 | output→output_2 | output_2→output |
|---|---:|---:|
| clean event Precision / Recall | 1.000 / 1.000 | 1.000 / 1.000 |
| clean FP / Miss / Dup | 0 / 0 / 0 | 0 / 0 / 0 |
| clean平均遅延 | 0.25 frame（約0.125秒相当） | 0.30 frame（約0.15秒相当） |
| clean最大遅延 | 1 frame | 1 frame |

stress条件での strict event 結果:

| stress | 両方向合計 FP / Miss / Dup | 最低event Precision / Recall | frame F1平均 |
|---|---:|---:|---:|
| shift ±2px | 0 / 0 / 0 | 1.000 / 1.000 | 0.968 |
| shift ±4px jitter | 0 / 0 / 0 | 1.000 / 1.000 | 0.959 |
| scale 90% | 0 / 0 / 0 | 1.000 / 1.000 | 0.973 |
| scale 110% | 0 / 0 / 0 | 1.000 / 1.000 | 0.977 |
| dark ×0.72 | 0 / 0 / 0 | 1.000 / 1.000 | 0.974 |
| bright ×1.28+8 | 0 / 0 / 0 | 1.000 / 1.000 | 0.956 |
| JPEG quality 30 | 0 / 0 / 0 | 1.000 / 1.000 | 0.963 |
| blur+noise | 0 / 0 / 0 | 1.000 / 1.000 | 0.966 |
| downscale 50% | 0 / 0 / 0 | 1.000 / 1.000 | 0.981 |
| combined degradation | 0 / 0 / 0 | 1.000 / 1.000 | 0.964 |

frame単位では少数のfalse positive frameが残りますが、2連続positiveを要求するevent化で除去できました。例えば試合後の大型白文字「パワーアップ」画面は低いthresholdではfalse positiveになり得る hard negative でした。threshold 0.2/0.25ではこの種の誤検出が出ました。joint capture + shift4 modelでは0.30–0.40の範囲で全stressイベント結果が同じくperfectだったため、その中間の0.35を採用しています。

## 検出方式の改善

従来:

1. 100msごとに推論
2. 10回連続positiveで発火
3. 発火後120秒は開始検出自体を停止

推奨:

1. 100msごとに推論
2. positive runが2回に達した立ち上がりで発火
3. negative runが3回に達するまでactive状態を保持
4. active中は再発火しない、解除後は即座に次イベントを検出できる
5. 固定cooldownなし

この方式では、同じ表示が続いても重複発火せず、次の試合間隔が120秒未満でも未検出になりません。browser上の理論確認時間は1秒から0.2秒へ短縮されます。データは0.5秒間隔なので、この0.8秒差はdataset event delayには直接表れません。

## 解像度・処理負荷の改善

`camera-app.html` には以下を反映しました。

- 1920×1080基準のROIを実際のcapture解像度に比例scale
- フルフレームcopyをやめ、start/deathの2つのROIだけを`drawImage`でcopy
- shape推論は400×400 ROIから直接32×32 grayscaleへbilinear補間
- median/95%分位点は256bin histogramで計算し、sortを回避
- browser/Pythonで同じ46次元特徴量を実装

ピクセルcopy量は full frame 2,073,600 pixels/frame から start+death ROIの約245,000 pixels/frame へ、約88%削減です。Node.jsによる近似benchmark（各3回の最小値）では、normalized shape特徴量は400×400入力から32×32化込みで **45.1µs/frame**、HOG 64×64特徴量だけで **342.2µs/frame** でした。HOG側は400×400 ROIから64×64へのresize費用を含まないため、shape特徴量の方がかなり軽いと考えられます。詳細は `experiments/results/start/start_browser_benchmark.json` を参照してください。

browser/Python end-to-end parity（positive139 + negative200 sample）では、推論確率の最大差 **4.06×10^-5**、threshold 0.35相当の判定差 **0件** でした。feature parity検査も `shape_invariant_feature_parity_test.py` に残しています。

## 再現方法

環境:

```bash
cd /path/to/splatoon_detect
source ../venv_splatoon/bin/activate  # この環境では /home/ubuntu/repos/venv_splatoon/bin/python
```

主な実験:

```bash
python experiments/start/start_baseline_eval.py
python experiments/start/start_cross_video_experiment.py
python experiments/start/start_shape_stress_experiment.py
python experiments/start/start_shape_joint_augment_experiment.py
python experiments/start/start_normalized_shape_experiment.py
python experiments/start/start_invariant_threshold_experiment.py
python experiments/start/start_shift_composite_experiment.py
python experiments/start/start_augmented_final_validation.py
python experiments/start/start_final_validation.py
```

推奨モデルの再学習:

```bash
python experiments/start/train_shape_start_model.py \
  --feature-type normalized \
  --joint-capture --include-shift4 \
  --threshold 0.35 \
  --model-json start_detect/shape_logistic_model.json \
  --model-pkl start_detect/shape_logistic_model.pkl
```

parity/benchmark:

```bash
python experiments/start/shape_invariant_feature_parity_test.py
python experiments/start/shape_browser_model_parity_test.py
node experiments/start/benchmark_shape_browser.js
```

## 失敗・残存リスク

- positive-only augmentationはstress Recallを上げる代わりにfalse positiveイベントを大きく増やしました。negativeも同時にaugmentするjoint augmentationが必要でした。
- binary bright-pixel thresholdは暗い映像で完全に崩壊しました。median基準の正規化が有効でした。
- contrast-only特徴量は理論的には魅力的でしたが、normalized特徴量を上回らなかったため採用しませんでした。
- randomized composite augmentationは追加効果がなく、学習条件を評価stressへ過剰に寄せる懸念があるため採用しませんでした。
- 使用データは2録画だけです。threshold 0.35やモデル選択はcross-video評価内で行っており、完全に独立した未知録画での保証ではありません。
- positive/negative境界のlabelにはfade in/outの曖昧さがあります。strict評価は保守的ですが、実際には正しい早出し検出をfalse positiveとして数える可能性があります。
- stressは100×100 dataset画像への合成変換です。実captureのレターボックス、game画面自体のcropずれ、極端な色温度変更までは検証していません。
- browser実機UIのend-to-end録画確認は未実施です。構文検査、数値parity、dataset simulationは実施済みです。

## 推奨導入

1. `camera-app.html` の既定を `shape-logistic` にする（実装済み）
2. positive probability threshold 0.35、enter2/exit3のedge-triggered state machineを使う（実装済み）
3. 旧detectorはquery parameterで残す:
   - `?startDetector=logistic`
   - `?startDetector=hog-svm`
   - 既定/推奨: `?startDetector=shape-logistic`
4. 実運用で新しいfalse positive/false negative画面が得られたら、特にhard negativeを追加してcross-video評価を再実行する
