# Death Detect / 武器認識 精度改善実験レポート

実施日: 2026-12-16
実験branch: `devin/1797356784-accuracy-experiments`
計算環境: CPUのみ（NVIDIA T4は存在するがdriver未導入のため未使用）

## 1. 結論

### Death Detect

推奨は **stress-augmented 64×64 HOG + RBF-SVM + edge-triggered state machine** です。

- 既存browser実装のraw-pixel logistic regressionは、crop位置・scale変化に非常に弱いことが分かりました。線形補間に修正した場合でも、stress下のframe Recallは `shift3` で約31%、`scale90` で約15%まで低下しました。
- 時系列holdoutで学習したHOG+RBF-SVMに、学習時だけ1件ずつrandom stress variantを加えた拡張版は、test cleanで frame Precision/Recallとも100%、stress平均F1 99.61%、stress最悪F1 97.60%でした。
- 既存の固定10秒cooldownは、データ上のdeath event間隔に対して長すぎ、cleanでもevent Recallが43–46%程度まで落ちる可能性があります。edge-triggered state machine（positive開始で1回発火し、連続negativeで再武装）では、augmented HOG+RBFのtest clean/stressで event Precision/Recallとも100%でした。
- CNNはclean精度は高いものの、HOG+RBFよりstressに弱いため現時点では推奨しません。CPU推論速度自体は100ms間隔に対して十分速く、速度ではなく頑健性が選定理由です。

### 武器認識

既存CNN構造と5frame集約はすでにかなり強く、session-awareな厳し目評価でもtest slot精度は99.67%でした。今回のablationでは、これを有意に上回る手法は確認できませんでした。

- 既存構造相当CNN・moderate augmentation・5frame quality集約: test exact top-1 99.67%、class top-1 100%、raw frame top-1 97.57%。
- light augmentationはvalidationでは100%に達しましたが、test exactは同じ99.67%で、stress raw frameは悪化しました。validationの完璧さだけで採用すべきではありません。
- strong augmentation、temporal attention pooling、集約方法変更も、test/validationで実用上明確な上積みはありませんでした。
- 残った唯一のtest exact errorは `Bamboozler 14 Mk I` → `Snipewriter 5H` で、同じchargerクラスでした。`Bamboozler 14 Mk I` はtrainに2 slot、validationに0 slotしかなく、稀有的な武器の評価不足が主要課題です。

## 2. 評価プロトコル

### Death Detect

データは1本の録画由来の連続crop 18,905枚（death 1,510 / not 17,395）です。従来実装のrandom stratified splitは、隣接するほぼ同じframeがtrain/testに入るためリークします。

今回はpositive-free gap内で時系列に分割しました。

| split | samples | positives | frame範囲 |
|---|---:|---:|---|
| train | 11,208 | 1,015 | 先頭–19413 |
| validation | 3,873 | 260 | 19413–23642 |
| test | 3,824 | 235 | 23642–末尾 |

評価は自然な陽性率のまま、cleanに加えて次のstressを適用しました: `shift3`, `shift6`, `scale90`, `scale110`, `dark`, `bright`, `jpeg25`, `blur_noise`, `combined`。

指標は次の3層です。

1. frame-level Precision/Recall/F1
2. 連続positive runをeventとしたevent Precision/Recall・検出遅延
3. browser実装に近いtrigger/cooldown、またはedge-triggered state machineによるevent counting

重要な制約として、dataset frame間隔のwall-clock秒数はrepo内情報だけでは確定できません。したがって `cooldown_frames=100` はbrowserの100ms間隔に対する10秒cooldown相当としての診断であり、元動画の正確な時間再現ではありません。

### 武器認識

既存評価はmatch単位でしたが、同じ録画session内の別matchがtrain/testに入ります。未知録画に近い評価として、録画session単位で分割しました。

| split | sessions | matches | crops | slots | weapons |
|---|---:|---:|---:|---:|---:|
| train | 5 | 148 | 5,915 | 1,183 | 173 |
| validation | 1 | 22 | 875 | 175 | 91 |
| test | 1 | 38 | 1,520 | 304 | 86 |

validation/testはそれぞれ1 sessionのみで、評価できる武器種も限られます。特にvalidationに存在しないweaponについては、model選択で検証できません。

## 3. Death Detectの結果

### 3.1 既存production実装の診断

既存browser実装は次の2点でtrain/serve不一致または運用上の問題がありました。

1. Python学習は `cv2.resize(..., INTER_LINEAR)` 相当、browser JSは最近傍resize
2. 固定10秒cooldown中は推論自体をskipする

保存済みraw-pixel logistic modelを時系列holdoutへ適用した結果です。`linear` は学習時と同じ補間、`nearest` は従来browser側の補間です。state machineは enter=1 / exit=3 です。

| preprocessing | split | stress | frame Recall | fixed-cooldown event Recall | state-machine event P/R |
|---|---|---|---:|---:|---:|
| linear | validation | clean | 99.2% | 46.2% | 100% / 100% |
| linear | validation | shift3 | 32.7% | 25.6% | 89.5% / 87.2% |
| linear | validation | scale90 | 9.2% | 5.1% | 100% / 17.9% |
| nearest | validation | clean | 75.4% | 35.9% | 100% / 84.6% |
| linear | test | clean | 100% | 43.2% | 100% / 100% |
| linear | test | shift3 | 31.1% | 24.3% | 85.7% / 81.1% |
| linear | test | scale90 | 14.9% | 10.8% | 100% / 21.6% |
| nearest | test | clean | 92.8% | 43.2% | 100% / 97.3% |

解釈:

- 最近傍補間の不一致だけでもclean性能が落ちます。今回 `death_detection.js` / `death_detection_nodejs.js` をOpenCV `INTER_LINEAR` に近いbilinear resizeへ修正しました。`death_resize_parity_test.py` ではOpenCVとの差が全画素1以下（87.4%は完全一致）でした。
- ただし補間修正だけでは、cropずれ・scale変化への弱さは解決しません。
- state machineはfixed cooldownより大幅にevent Recallを改善しますが、raw-pixel model自体がshift/scaleに弱いため、model側の置き換えも必要です。

### 3.2 時系列splitでのmodel比較

validation clean+stressで閾値と後処理を選択し、testを最終評価した結果です。inference時間は並列実験中のCPU測定なので絶対値は保守的です。idle測定は `results/death/inference_benchmark.json` を参照してください。

| model | test clean P/R/F1 | stress mean F1 | stress worst F1 | clean event P/R | 推論時間目安 |
|---|---:|---:|---:|---:|---:|
| HOG + RBF-SVM balanced + augmentation | 100 / 100 / 100% | 99.61% | 97.60% (`shift6`) | 100% / 100% | 約0.56ms/frame batch時 |
| HOG + RBF-SVM balanced | 99.58 / 100 / 99.79% | 99.42% | 96.49% (`shift6`) | 100% / 100% | 約0.47ms/frame |
| HOG + linear SVM balanced | 98.74 / 100 / 99.37% | 98.67% | 94.20% | 94.9% / 100% | 約0.16ms/frame |
| HOG + logistic balanced | 99.16 / 100 / 99.58% | 99.09% | 95.81% | 97.4% / 100% | 約0.17ms/frame |
| HOG + logistic all-negative | 81.31 / 100 / 89.69% | 86.28% | 71.94% | 92.5% / 100% | 約0.43ms/frame |
| compact UI features + logistic | 97.92 / 100 / 98.95% | 96.06% | 82.96% | 92.5% / 100% | 約0.83ms/frame |
| HOG logistic + augmentation | 98.74 / 100 / 99.37% | 97.96% | 94.74% | 94.9% / 100% | 約0.43ms/frame |
| small CNN clean | 94.76 / 100 / 97.31% | 95.94% | 91.20% (`combined`) | 74.0% / 100% | 約4.5ms/frame |
| small CNN augmented | 99.58 / 100 / 99.79% | 98.32% | 91.78% (`shift6`) | 97.4% / 100% | 約4.1ms/frame |

観察:

- augmented HOG+RBFがclean/stress/eventで最良で、speedも実用範囲でした。
- CNN augmentationはstress平均を改善しましたが、`shift6` や `combined` ではHOG+RBFに届きませんでした。推論速度は実用範囲なので、不採用理由は速度ではなくstress頑健性です。
- augmentation付きHOG logisticは改善しませんでしたが、同じaugmentationをRBF-SVMへ適用すると明確に改善しました。失敗はaugmentation自体ではなく、linear/logistic modelの表現力に依存していました。
- all-negativeをclass weightだけで学習する設定はRecallは高いもののPrecisionが大きく悪化しました。balanced samplingが重要です。
- raw-pixel SGD logistic retrainも試しましたが、12,288次元raw入力では学習・評価が実験上の bottleneck になり、既存不良点を考えて早期に中止しました。

### 3.3 event counting後処理

augmented HOG+RBFのvalidationで選ばれた閾値は `0.3281`、frame postprocessはrawでした。Browserのfixed cooldownとedge-triggered state machineを比較した結果です。

| trigger | validation mean event F1 | test mean event F1 | test mean P/R |
|---|---:|---:|---:|
| 1連続 + cooldown 0 | 25.8% | 27.2% | 15.8% / 99.7% |
| 2連続 + cooldown 0 | 46.0% | 50.0% | 34.1% / 94.3% |
| 2連続 + cooldown 30 | 95.9% | 94.1% | 100% / 88.9% |
| 2連続 + cooldown 100（既存相当） | 63.2% | 60.1% | 100% / 43.0% |
| state machine enter=1 / exit=3 | 98.7% | 99.9% | 100% / 99.7% |

state machineでは、positive区間内で何度も発火せず、negativeが連続した時だけ再武装します。augmented HOG+RBFでは、cleanと全stress条件でtest event Precision/Recallとも100%でした。

ただしvalidationでは `exit=2` 以上の差はほぼ出ず、`exit=3` はdebounceと再武装速度の実用上の妥協値です。frame間隔が100msなら300msに相当します。実際のデス通知が残像・フェードでちらつく場合は、exit frameを調整してください。

このstate machineは `death-counter-camera.html` に実験的実装として反映しました。

### 3.4 誤検出・未検出の傾向

montage:

- validation: `results/death/death_errors_hog_rbf_augmented_validation.png`
- test: `results/death/death_errors_hog_rbf_augmented_test.png`

傾向:

- 高score false positiveの多くは、通知のフェードイン/フェードアウトらしき半透明状態でした。negativeラベルだが通知が見えるため、厳密な誤検出というよりboundary labelingの曖昧さです。
- augmented modelのtest errorは16件すべてfalse negativeで、主に `shift6` / `combined` のcropずれでした。event単位では後続/先行frameで捕捉できるため、frame Recallほどevent Recallは低下しませんでした。
- testの代表的FP `output_2_26340`、validationの `output_2_21528` / `output_2_22997` はいずれも通知が画面上に見えます。現行ラベルが「完全表示のみpositive」なのか、単純な誤ラベルなのかを確認する価値があります。

したがって、報告したframe/event Precisionは保守側です。フェード中もpositiveとみなすなら実効Precisionはさらに高い可能性があります。

## 4. 武器認識の結果

### 4.1 既存cross-match baselineの再現

新しいrandom seedでmatch単位分割を再現学習したbaselineは、test exact top-1 98.08%、top-3 99.52%、whole-match 84.62%でした。公開済み結果と同程度ですが、この分割は同一録画sessionの別matchをtestに含みます。

### 4.2 session-aware model比較

testはsession `19ac1c550cd7d3f5849a3836` のみ、checkpoint選択はvalidation sessionのみです。5frame quality-weighted mean集約の結果です。

| variant | validation clean / stress mean | test exact top-1 | test class top-1 | test raw frame / stress worst raw |
|---|---:|---:|---:|---:|
| baseline augmentation | 98.86% / 98.78% | 99.67% | 100% | 97.57% / 95.39% |
| baseline augmentation without flip | 99.43% / 98.94% | 99.34% | 100% | 96.84% / 95.46% |
| light augmentation | 100% / 99.51% | 99.67% | 100% | 97.37% / 91.97% |
| strong augmentation | 97.71% / 97.47% | 99.67% | 100% | 96.91% / 95.59% |
| light / width 0.75 | 99.43% / 98.45% | 99.34% | 99.67% | 96.71% / 90.20% |

- full-widthの3者ともtest exactは同じ1 slot errorでした。
- lightはvalidationでは最良ですが、test raw frameのstress worstが悪く、未知映像への頑健性ではbaseline augmentationを上回る根拠になりませんでした。
- strongはvalidation/testとも上積みなしでした。
- flipを外したbaselineはvalidationでは最良でしたが、test exactは99.34%へ低下し、stress worst rawもほぼ同じでした。validation 1 sessionだけの差を採用根拠にできない典型例です。
- width 0.75はbatch40中央値で約12%高速化しましたが、exact/class/stressが悪化しました。速度が問題にならない限り採用しません。
- よって現時点では、既存のmoderate augmentationを維持するのが妥当です。

### 4.3 集約方法とtemporal attention

`mean`, `quality`, `median`, logit平均、best-quality、class-max、state重みなどをvalidationで比較しました。light modelでは `class_max` がわずかに最良でしたが、testでも exact 99.67%のままで、stress worstは99.01%から99.34%へ小さく改善しただけでした。誤検出slotは変わりませんでした。

encoderを既存CNNで初期化した5frame temporal attention poolingも試しました。初期run12 epochとcontinuation 8 epochまでのvalidationでは clean 98.29%、stress mean 95.92%にとどまり、light augmentationのframe単位CNN + quality集約（validation clean 100%、stress mean 99.51%）に届きませんでした。今回のデータ量・計算量では有効な改善とは言えません。

### 4.4 誤認識の傾向

frame-levelでは次の傾向がありました。

| 条件 | frame accuracy |
|---|---:|
| alive | 98.97% |
| down | 100% |
| unknown/transition | 84.11% |
| opening ordinal 0 | 99.67% |
| opening ordinal 1 | 93.42% |
| opening ordinal 2 | 95.72% |
| opening ordinal 3 | 99.34% |
| opening ordinal 4 | 99.67% |

- raw frame errorはtransition/`unknown` frameに集中します。5frame quality集約がこれらをほぼ吸収しています。
- 正解frameの平均marginは0.912、error frameは0.078で、errorは低confidenceに集中しています。
- slot-levelの唯一のtest errorは `Bamboozler 14 Mk I` → `Snipewriter 5H`（同じcharger）で、5frame中4frameが誤っていました。
- `Bamboozler 14 Mk I` はtrainに2 slotだけでvalidationには0件です。このerrorを直接対処するには、少数weaponの追加収集が必要です。test errorを見てweapon個別に調整するとtest leakageになるため、今回は行っていません。

## 5. 推論速度

idle benchmarkは `results/death/inference_benchmark.json` と `results/weapon/inference_benchmark_w075.json` に保存しています。前処理込みの単発推論中央値は、raw-pixel logistic 0.60ms/frame、plain HOG+RBF 1.20ms/frame、augmented HOG+RBF 1.29ms/frame、small CNN 1.03ms/frameでした。batch処理ではaugmented HOG+RBF 0.56ms/frame、small CNN end-to-end 0.26ms/frameでした。いずれもbrowserの100ms間隔に対して十分速く、Death Detectのmodel選定で速度は決定要因になりません。augmented HOG+RBFの実装上の弱点は、JavaScriptへ移植する場合の実装量と2.7MBのcompressed model artifactです。

武器CNNのcontrolled inference benchmarkでは、full-widthがbatch40で中央0.62ms/crop、width 0.75がbatch40で0.54ms/cropでした（`results/weapon/width_speed_comparison.json`、inferenceのみ）。8人×5frameの40cropでも実用範囲ですが、width 0.75は頑健性低下を伴いました。

## 6. 推奨導入順序

1. **すぐ適用できる低リスク修正**
   - `death_detection.js` / `death_detection_nodejs.js` のresizeをbilinearへ修正する（今回適用済み）
   - fixed cooldownをedge-triggered state machineへ置き換える（今回 `death-counter-camera.html` に適用済み）
2. **Death Detect modelをHOG+RBFへ置き換える**
   - artifact: `results/death/hog_rbf_augmented_model.pkl`, `hog_rbf_augmented_scaler.pkl`, `hog_rbf_augmented_params.json`
   - browserへ直接載せる場合はHOGとRBF-SVM inferenceのJS実装、またはPython側推論が必要です。実装コストを下げる場合はHOG+logisticが次点ですが、stress worstは約1ポイント悪化します。
3. **武器認識は既存CNN + moderate augmentation + quality-weighted mean 5frame集約を維持する**
   - 今回のlight/strong/attention/width縮小/集約変更は採用根拠不足です。
   - 速度改善が必要な場合だけwidth 0.75を再検討してください。
   - production用に再学習する場合は、protocol確定後に全sessionをtrainへ戻す選択肢があります。ただし未知映像への unbiased test は残らないため、少なくとも1件の将来録画を最終確認用に残す方が安全です。
4. **データ整備**
   - Death Detectのフェードイン/アウト境界のラベル規約を決める。
   - weapon validationに全weapon、特に少数weaponを含める。`Bamboozler`系や`Snipewriter`系は追加収集候補です。
   - 可能なら未知の録画sessionをもう1つtest用に確保する。

## 7. 再現方法

実験依存関係は `experiments/requirements.txt` に固定しています。既存の `death_detect/requirements.txt` でも、OpenCV 5系で `cv2.HOGDescriptor` が利用できない環境があったため `<5` に制限しています。

```bash
python3 -m venv ../venv_splatoon
../venv_splatoon/bin/pip install -r experiments/requirements.txt

# Death Detect: 特徴量modelの中間評価
../venv_splatoon/bin/python experiments/death/death_experiment.py

# Death Detect: 最終比較（CNNなし版は --skip-cnn）
../venv_splatoon/bin/python experiments/death/death_final_eval.py --skip-cnn \
  --output /tmp/death_final_feature_results.json

# production baseline / deployment後処理 / state machine / error montage
../venv_splatoon/bin/python experiments/death/death_production_baseline.py
../venv_splatoon/bin/python experiments/death/death_deploy_postprocess.py
../venv_splatoon/bin/python experiments/death/death_hog_augmented_rbf.py
../venv_splatoon/bin/python experiments/death/death_state_machine_eval.py
../venv_splatoon/bin/python experiments/death/death_error_analysis_scores.py
../venv_splatoon/bin/python experiments/death/death_error_analysis_scores.py \
  --scores experiments/results/death/death_hog_augmented_rbf_scores.npz \
  --params experiments/results/death/hog_rbf_augmented_params.json \
  --output experiments/results/death/death_error_analysis_hog_augmented.json \
  --name hog_rbf_augmented
../venv_splatoon/bin/python experiments/death/death_resize_parity_test.py

# 武器認識: 既存cross-match baselineの再現
../venv_splatoon/bin/python weapon_cnn/train.py weapon_cnn/data/dataset_20261216 \
  --protocol experiments/results/weapon/crossmatch_protocol_20261216.json \
  --output weapon_cnn/data/run_baseline_20261216 --epochs 60 --seed 20261216
../venv_splatoon/bin/python weapon_cnn/evaluate.py weapon_cnn/data/dataset_20261216 \
  --checkpoint weapon_cnn/data/run_baseline_20261216/best.pt \
  --protocol experiments/results/weapon/crossmatch_protocol_20261216.json \
  --output weapon_cnn/data/evaluation_baseline_20261216

# 武器認識: session-aware学習と評価（例）
../venv_splatoon/bin/python experiments/weapon/weapon_session_experiment.py train \
  weapon_cnn/data/dataset_20261216 --output weapon_cnn/data/session_base25_20261216 \
  --augment baseline --epochs 25
../venv_splatoon/bin/python experiments/weapon/weapon_session_experiment.py evaluate \
  weapon_cnn/data/dataset_20261216 \
  --checkpoint weapon_cnn/data/session_base25_20261216/best.pt \
  --output weapon_cnn/data/eval_session_base25_20261216

# flipなしbaseline（validationでは良いがtestでは不採用）
../venv_splatoon/bin/python experiments/weapon/weapon_session_experiment.py train \
  weapon_cnn/data/dataset_20261216 --output weapon_cnn/data/session_base_noflip25_20261216 \
  --augment baseline_noflip --epochs 25
../venv_splatoon/bin/python experiments/weapon/weapon_session_experiment.py evaluate \
  weapon_cnn/data/dataset_20261216 \
  --checkpoint weapon_cnn/data/session_base_noflip25_20261216/best.pt \
  --output weapon_cnn/data/eval_session_base_noflip25_20261216

# 速度重視width 0.75 variant（今回は不採用）
../venv_splatoon/bin/python experiments/weapon/weapon_session_experiment.py train \
  weapon_cnn/data/dataset_20261216 --output weapon_cnn/data/session_light_w075_20261216 \
  --augment light --width-mult .75 --epochs 18
../venv_splatoon/bin/python experiments/weapon/weapon_session_experiment.py evaluate \
  weapon_cnn/data/dataset_20261216 \
  --checkpoint weapon_cnn/data/session_light_w075_20261216/best.pt \
  --output weapon_cnn/data/eval_session_light_w075_20261216

# light augmentation checkpoint（集約実験で使用）
../venv_splatoon/bin/python experiments/weapon/weapon_session_experiment.py train \
  weapon_cnn/data/dataset_20261216 --output weapon_cnn/data/session_light_20261216 \
  --augment light --epochs 25

# temporal attention pooling（今回はvalidationで不採用）
../venv_splatoon/bin/python experiments/weapon/weapon_temporal_experiment.py train \
  weapon_cnn/data/dataset_20261216 --output weapon_cnn/data/temporal_light_init_20261216 \
  --augment light --epochs 12 --init-encoder weapon_cnn/data/session_light_20261216/best.pt
../venv_splatoon/bin/python experiments/weapon/weapon_temporal_experiment.py train \
  weapon_cnn/data/dataset_20261216 --output weapon_cnn/data/temporal_light_init2_20261216 \
  --augment light --epochs 8 --init-temporal weapon_cnn/data/temporal_light_init_20261216/best.pt

# 集約・error analysis
../venv_splatoon/bin/python experiments/weapon/weapon_aggregation_experiments.py \
  weapon_cnn/data/dataset_20261216 --checkpoint weapon_cnn/data/session_light_20261216/best.pt \
  --output experiments/results/weapon/aggregation_test_light.json
../venv_splatoon/bin/python experiments/weapon/weapon_error_analysis.py \
  weapon_cnn/data/dataset_20261216 --checkpoint weapon_cnn/data/session_base25_20261216/best.pt \
  --split test --output experiments/results/weapon/weapon_error_analysis_base_test.json

# idle / width benchmark
../venv_splatoon/bin/python experiments/benchmark_inference.py
../venv_splatoon/bin/python experiments/weapon/weapon_width_speed_benchmark.py
```

武器用 prepared dataset `weapon_cnn/data/dataset_20261216` は約721MBでgit管理外です。session分割の仕様は `results/weapon/session_protocol.json`、今回評価したbaseline checkpointは `results/weapon/session_base25_best.pt` に保存しています。

## 8. 残存リスク

- Death Detectは1本の録画のみに由来し、真の未知録画ではさらにcapture条件が変わる可能性があります。stress評価は代理です。
- Death Detectのevent間隔が通常の一人視点deathとして不自然に短く見える箇所があります。対象が本人デスのみなのか、kill feed全般なのか、元映像が編集済みなのかを確認すると後処理パラメータをより確実に決められます。
- weapon validation/testは各1 sessionです。test exact差1 slotは統計的に小さいため、今回の差分を過度に解釈すべきではありません。
- 今回test errorを見てweapon個別の対策はしていません。今後weaponを追加収集した場合は、testは引き続き最終確認のみに使うべきです。
