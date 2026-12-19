# Blood Cell Image Classification on BloodMNIST (PyTorch)

MedMNIST (BloodMNIST, 64x64, 8 classes, 17,092 images) を対象に、画像前処理・EDA・自作CNN実装・ResNet18転移学習・混同行列および誤分類画像のエラー分析を行った実験リポジトリです。

## 1. データセットと前処理
- データセット: MedMNIST v2 `BloodMNIST` (Train: 11,959 / Val: 1,712 / Test: 3,421)
- 最大約2.7倍のクラス不均衡があるため、Accuracyに加え **Macro F1-score** を主要評価指標として採用。
- 訓練データのみからRGB統計量を算出（`float32` 累積加算の情報落ちを回避するため `float64` で集計）。

![Class Distribution](outputs/01_class_distribution.png)
![Sample Images](outputs/02_sample_per_class.png)
![OpenCV Pipeline](outputs/03_opencv_pipeline.png)

## 2. 実験条件とモデル比較結果

検証データの Macro F1-score 最大のモデルを選択し、テストデータで1回のみ最終評価を実施しました。

| 実験 | モデル | データ拡張 | 学習率制御 | Val Macro-F1 | Test Acc | Test Macro-F1 |
|---|---|---|---|---:|---:|---:|
| Exp 1 | 自作3層CNN | なし | Adam (lr=1e-3) | 0.9743 | 0.9690 | 0.9669 |
| Exp 2 | 自作3層CNN | あり | Adam (lr=1e-3) | 0.9621 | 0.9629 | 0.9644 |
| **Exp 3** | **ResNet18 (転移学習)** | **あり** | **AdamW (3e-4) + CosineLR** | **0.9953** | **0.9901** | **0.9913** |

![CNN Learning Curves](outputs/04_cnn_learning_curves.png)

## 3. 混同行列と誤分類サンプルの考察

![Confusion Matrix](outputs/05_confusion_matrix.png)
![Misclassified Samples](outputs/06_misclassified_samples.png)

- テスト3,421枚中の誤分類34枚のうち、**約65%（22枚）が `3: immature_gran`（幼若顆粒球）と `6: neutrophil`（成熟好中球）の相互誤分類**に集中。
- 幼若顆粒球は好中球へ分化・成熟する直前の同一系統細胞であり、成熟に伴い核が連続的にくびれて変形するため、形態学的な境界領域にある中間段階の細胞で迷っていることが確認できた。

## 4. 再現手順
- `pip install -r requirements.txt`
- `python 01_eda_and_opencv.py`
- `python 02_train_cnn.py`
- `python 03_resnet_and_analysis.py`

## 5. 出典
- Yang et al., "MedMNIST v2", Scientific Data, 2023. / Acevedo et al., Data in Brief, 2020 (CC BY 4.0).
