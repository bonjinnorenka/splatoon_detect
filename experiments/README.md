# 精度改善実験（Death Detect / 武器認識）

このdirectoryには2026-12-16の実験用コードと結果を保存しています。`main`の製品modelを直接置き換えるのではなく、ベースラインと改善候補を再現可能な形で比較することが目的です。

## 共通方針

- 近傍frame・同一試合・同一録画sessionのリークを避ける。
- モデル・閾値・後処理はvalidationだけで選択する。
- testは選択確定後の最終評価に使う。
- 成功・失敗を問わず、推論速度と併せて記録する。

## Death Detect

`death_detect/data` は1本の録画由来の連続frameで、従来のrandom stratified splitでは隣接frameがtrain/testに混入します。実験ではframe `19413` / `23642` のpositive-free gapを境界にした時系列 train/validation/test を使います。

評価は自然な陽性率のまま、次の3系統です。

1. cleanなheld-out frame
2. cropずれ・scale・輝度・JPEG圧縮・blur/noise・複合変化のstress
3. frame単位に加えたイベント単位Precision/Recallと検出遅延

主要スクリプト:

- `death/death_experiment.py`: 時系列split、特徴量、stress変換、frame/event metric
- `death/death_final_eval.py`: validation選択済みモデル・後処理・閾値の最終比較
- `death/death_error_analysis_scores.py`: 保存済みscoreから誤検出/未検出の抽出とmontage生成
- `death/death_deploy_postprocess.py`: HOG+RBF deployment artifactとpostprocess比較
- `death/death_state_machine_eval.py`: edge-triggered state machine比較
- `death/death_production_baseline.py`: 既存production modelの補間・stress・後処理診断
- `death/death_resize_parity_test.py`: browser bilinear resizeとOpenCVの数値比較
- `death/death_hog_augmented_rbf.py`: augmentation付きbalanced HOG+RBFの追加検証

## 武器認識

既存CNNのcross-match評価では、同じ録画sessionの別試合がtrain/testに入ります。未知映像に近い評価として、録画session単位で次のように分けます。

- train: `61b130ce8a3c46d2`, `73292737653559f7de997d46`, `bdaa17824cb04961`, `da92b28605fd4aef`, `e9ef5b0321984e59`
- validation: `5ffc9f005c2d4ddf`
- test: `19ac1c550cd7d3f5849a3836`

session分割の件数と根拠は `results/weapon/session_protocol.json` に保存しています。

主要スクリプト:

- `weapon/weapon_experiments.py`: 入力解像度・augmentation・幅のablation
- `weapon/weapon_session_experiment.py`: session-aware学習と評価
- `weapon/weapon_aggregation_experiments.py`: 先頭5frameのlabel-blind集約方法比較
- `weapon/weapon_error_analysis.py` / `weapon_frame_error_analysis.py`: slot/frame単位のerror analysis
- `weapon/weapon_temporal_experiment.py`: 5frame temporal attention pooling
- `benchmark_inference.py`: idle条件のCPU推論benchmark
- `weapon/weapon_width_speed_benchmark.py`: full-width/width 0.75のinterleaved speed比較

## 結果

最終的な数値・比較・失敗事例・推奨手法は `EXPERIMENT_REPORT.md` を参照してください。
