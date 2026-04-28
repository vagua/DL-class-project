# Lab3 — 花卉分類 + Semi-Supervised Learning

五類花卉分類 (daisy、dandelion、rose、sunflower、tulip)，資料集分成 labeled 跟 unlabeled。兩階段流程：先用自製的輕量 ViT/CNN 混合架構做 supervised training，再用 pseudo-label 在 unlabeled 上做 semi-supervised refinement。

**成績**：Val acc **0.885** / Public test acc **0.879** ｜ Kaggle 班級競賽 **4 / 15**

## 實作內容

- **自製 MobileViT-UltraLite** — MobileViT 的精簡版本（10 階段，channel 16→640），針對資料集大小調整。Depthwise stem、三層 MV2 block 抓 local 特徵、兩個單層 MobileViT block 抓 global context、最後 1×1 + GAP + FC head。
- **重度 augmentation pipeline** — RandomResizedCrop、RandomRotation、ColorJitter、RandomGrayscale、RandomPosterize、RandAugment、RandomErasing。是看到一開始 train/val gap 過大、模型 overfit 之後刻意疊上去的，目的是讓 train 分布逼近 val。
- **Pseudo-label semi-supervised loop** — 每 20 epoch 重新 label 一次 unlabeled 池，confidence threshold 設 0.92，把 labeled 跟 pseudo set 合併進下一輪訓練。
- **Activation function ablation** (ReLU vs Sigmoid vs SiLU) 跟 **Grad-CAM + confusion matrix** 分析。

## 方法

### Activation function 比較
同一個架構跑三種 activation 各 100 epoch。Sigmoid 收斂最慢、震盪最大；ReLU 跟 SiLU 接近，SiLU 的 loss 曲線稍微平滑。

| Activation | 最終 Train Acc | 最終 Val Acc |
|---|---|---|
| ReLU | 0.9275 | 0.7434 |
| Sigmoid | 0.7742 | 0.5855 |
| **SiLU (Swish)** | **0.9467** | **0.7478** |

### 模型選擇
一開始試了 ConvNeXt 跟一個簡易 ViT (3 層 conv + positional embedding + MHSA + FFN + MLP head)。兩個準確度都拉得上來但是訓練速度太慢，沒辦法在預算內 iterate。最後選了 MobileViT 並把 channel 再縮小，騰出空間去配更激烈的 augmentation。

### Supervised 階段
- AdamW，lr 3e-4，weight_decay 0.02 (試過 1e-4 沒什麼差)
- CosineAnnealingLR，eta_min 7e-6，跑 600 epoch
- CrossEntropyLoss + label smoothing 0.1
- Attention 跟 FFN 都加 dropout 0.2

最後 Train 0.840 / Val 0.868。在 600 epoch 之後可以看到輕微 overfit。

### Semi-supervised 階段
從 supervised 的 checkpoint 接著訓練 300 epoch：
- Pseudo-label threshold 0.92 — 試出來的甜蜜點：太高會只 overfit 到簡單樣本，太低會 noise 太多
- 每 20 epoch 重新 label 一次 (pseudo set 從 931 → 985 樣本)
- 固定 lr 7e-5 (介於 supervised 一開始的 3e-4 跟 cosine 結尾的 7e-6 之間)，讓模型可以繼續探索但不會忘掉前面學的
- 看到 val 開始平掉就停在 300 epoch

## 取捨跟沒成功的嘗試

- **ConvNeXt 跟自製 ViT** 效果有，但 iteration 時間太久。對這個資料集大小來說，「小模型 + 強 augmentation」打贏「大模型 + 標準 augmentation」。
- **Pseudo-label threshold** 有明顯的甜蜜點 — 0.95 跟 0.85 都比 0.92 差。
- **Pseudo-label 動態 threshold 跟 loss 加權** 應該還可以推過 0.885，但這版沒做。

## 結果分析

Confusion matrix 顯示 tulip ↔ dandelion、rose → tulip 是主要的錯誤 pair。Grad-CAM 看得出來模型判 daisy 的時候會專注在花瓣區域，符合直覺。

## 檔案

- `Lab3.ipynb` — 完整 pipeline (model、train、semi-supervised loop、analysis)
