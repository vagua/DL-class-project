# Lab4 — BCSS 病理影像語意分割

BCSS (Breast Cancer Semantic Segmentation) 資料集上的多類別語意分割。Train set 約 2 萬多張，三個前景類別比例接近 1/3。

**成績**：mIoU **0.53** (UNet 0.51 + 後處理 +0.02) ｜ Kaggle 班級競賽 **4 / 15**

## 實作內容

- **5 階段 UNet** — DoubleConv block 採 BatchNorm + Dropout 0.2，channel ladder 64 → 128 → 256 → 512 → 1024 → 2048，up path 對稱。Dropout 放在 DoubleConv 裡面，主要是壓制最深層的 overfit。
- **Loss 組合**：FocalLoss(α=1.0, γ=2.0) + DiceLoss。試過 CE + Dice 跟加權版本，差別不大 (因為三類 distribution 接近平衡)。
- **Augmentation pipeline (Albumentations)** — HorizontalFlip、VerticalFlip、Affine (scale 0.9–1.1, rotate ±15°)。刻意保守，因為太激烈的 augmentation 一方面拉長訓練時間，一方面怕破壞掉小結構。
- **針對病理影像的 mean/std**：mean=[0.7, 0.5, 0.7]、std=[0.15, 0.15, 0.15]，沒有沿用 ImageNet 預設。
- **TTA + 後處理 pipeline** — 8 個旋轉角度 TTA 在 probability space 平均，接形態學 close (k=3, iter=1)、open (k=6, iter=1)、median blur (k=3)、small-component removal (min_size=1200, connectivity=2)，後處理只套在前景兩類上。

## 方法

### 架構深度 ablation
| 深度 | 最佳 mIoU |
|---|---|
| 3 階段 (64→512) | 0.46–0.48 |
| 4 階段 (64→1024) | 0.50 |
| **5 階段 (64→2048)** | **0.51** |

3 層明顯 capacity 不足、4 層平掉、5 層還在進步但有可見的 overfit。要再上去就要換 TransUNet 這類更複雜的架構。

### BatchNorm vs GroupNorm
GroupNorm 試了一輪，理論上不受 batch size 限制 (這次 batch_size=16 是被 VRAM 卡住的)，但實際訓練比較震盪、最終結果比 BN 差。最後保留 BN。

### Loss function
FocalLoss + DiceLoss vs CrossEntropy + DiceLoss 沒有明顯差別，跟三類接近平衡有關。試過 0.4·CE + 0.6·Dice 這種加權組合，也沒什麼差。

### 後處理 — 那 +0.02 是怎麼來的
單做 TTA 反而 -0.01。一開始的後處理塞了補洞、移噪點等很多步驟，越做越糟掉到 0.40。跟同學討論後改成上面那組參數：小 close 把邊界貼合、大 open 切掉細小的 spurious connection、輕微 blur、然後比較積極的 small-component removal，但只套在前景兩類上 (避開 background 才不會吃掉真實結構)。這樣 TTA 的損失就賺回來了，而且還多 +0.02。

實際 before/after 圖可以看到一致地把斑點 artifact 跟孤立的 false positive 移除，同時保留主要結構。

## 取捨跟沒成功的嘗試

- **激烈的 augmentation** (重 color jitter、elastic deformation) — 拉長訓練但沒提升 IoU，病理影像本身 texture-heavy，太強的擾動會破壞診斷特徵。
- **單做 TTA** 不是免費的 — 8 個旋轉平均出來的邊界比較模糊，反而被 metric 扣分。
- **暴力後處理** 會吃掉真信號 — connectivity threshold 跟「只套在前景類」這兩個設定都很關鍵。
- 要再往上跳，就是換更強的 backbone (TransUNet、SegFormer) 那一條路。

## 檔案

- `Lab4.ipynb` — UNet、訓練、TTA、後處理 pipeline
