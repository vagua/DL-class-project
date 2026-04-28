# Lab5 — YOLOv3 物件偵測

Pascal VOC 風格資料集上的物件偵測，從零開始訓練 + backbone replacement。

**成績**：mAP **0.7504**，最佳出現在 ~110 epoch ｜ Kaggle 班級競賽 **1 / 15 (第一名)**

## 實作內容

- **Backbone 替換** — 從 DarkNet53 換成 ResNet-50 跟 ConvNeXt-base，配合 YOLOv3 head 的三個偵測 scale 調整 channel 寬度。
- **YOLOv3 head 適配** — 保留標準的三尺度設計 (大/中/小物體三個分支)，每個分支 5 層 ConvBlock 加強特徵、3×3 detect_conv 強化定位/邊界、upsample 把深層資訊餵回淺層。
- **Loss 函數重寫** — 修了原本 box loss 的數值穩定性問題 (原本對 `exp()` 的輸入沒有限制範圍，某些 batch 會溢位)。Objectness loss 從 FocalLoss 改成 BCE + IoU-based ignore mask：跟任一 GT box IoU 大於 0.5 的預測會被排除在 no-object penalty 外，讓梯度集中在真正的 background 錯誤上。
- **Mixup + Mosaic augmentation** — 除了標準的 resize/crop/色相亮度對比度以外。Mixup 把兩張圖線性疊加，可以讓物體變半透明 (像玻璃後面的東西)，也減少模型過度自信。Mosaic 把 4 張圖拼成一張大圖，讓模型同時看到大物體跟貼在四個角落的小物體 — 比 random crop 更不容易把小物體切掉。

## Backbone 比較

| Backbone | Batch | mAP (train set) | 備註 |
|---|---|---|---|
| DarkNet-53 | — | ~0.50 (200 epoch) | baseline |
| ResNet-50 | 32 | **0.52** | 同樣 lr 1e-3 下意外勝出 |
| ConvNeXt-base | 18 | ~0.4x | VRAM 受限 batch + 固定 lr → 沒收斂好 |

直覺上 ConvNeXt-base 應該贏 ResNet-50，結果相反。可能原因：第一，模型大導致 batch size 只能到 18，跟 BN 風格的偵測訓練不太合；第二，lr 1e-3 對 ConvNeXt 的參數量來說太大。後來加上更多 augmentation 跟調整 lr 之後 ConvNeXt 才追回來，但這個經驗值得記：**訓練預算跟 batch size 受限的時候，模型大不一定比較好**。

## 方法細節

### Loss 正確性
原本 box loss 的程式碼直接構造 `exp(t_w)`、`exp(t_h)` 沒做 clamp，少數 batch 會溢位把訓練搞壞。改成輸入先 clip、用 log-space anchor，讓梯度大小有界。

### Objectness 用 ignore mask
BCE + ignore mask 實際上贏 FocalLoss。直覺：FocalLoss 是把所有「簡單負樣本」全域降權，但真正的問題是「接近正樣本的負樣本」(高 IoU 但不是 assigned positive 的候選 anchor)。把這些 mask 掉之後，網路就可以從確定的負樣本學東西，不會被那些模糊的拖著走。

### 真正關鍵的 augmentation
Mosaic 是單一最大的提升。它強制每個 batch 都包含貼在角落的小物體，避開了 vanilla random crop 那種「這個 mini-batch 沒有小物體」的 failure mode。Mixup 的提升比較小，但是穩定的 regularization gain。

## 取捨跟沒成功的嘗試

- **ConvNeXt-base** 沒調 lr/batch 直接套會輸給較小的 backbone。
- **激烈的 augmentation 是「啟用」大模型的鑰匙** — 沒有 Mosaic/Mixup，ConvNeXt 還沒收斂就 overfit 了。
- **FocalLoss 對 objectness** 在這個資料集輸給 BCE + ignore mask。

## 檔案

- `Lab5.ipynb` — 訓練 pipeline
- `src/yolo.py` — YOLOv3 head + backbone 介接
- `src/dataset.py` — VOC 風格偵測 dataset、augmentation pipeline
- `src/eval_voc.py` — VOC mAP 評估
- `src/config.py` — anchors、grid sizes
