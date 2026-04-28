# Lab6 — Transformer Encoder-Decoder 摘要

抽象式摘要，pretrained encoder + 自訂 Transformer decoder。基本任務給的是 frozen encoder + 12 層 decoder；目標是把 public test 分數推過預設訓練配方。

**成績**：Public test **0.16065**

## 實作內容

- **Decoder 架構調整** — 從 12 層 (太早 overfit) 縮到 4 層，FFN 加寬到 `d_model * 4 = 3072`。Multi-head attention 12 個 head、d_model 768、d_k = d_v = 64。
- **解凍 encoder** — 釋放 encoder 最後 6 層，讓 encoder 可以跟 decoder 一起 co-adapt，而不是把 encoder 當固定的 feature extractor。
- **Layer-wise learning rate** — encoder 設 2e-5 (慢，保留 pretrained feature)、decoder 設 1e-4 (快，從零開始學)。這個很關鍵：用單一 global lr 不是把 encoder 燒爛就是 decoder 餓死。
- **Scheduled sampling 線性衰減** — 前 20% epoch 純 teacher forcing，之後 TF 機率從 1.0 線性降到 0.5 (clamp 在 0.5 以上，因為降到 0 會在 PPL 還很高的時候 destabilize 訓練)。
- **Beam search decoder** + length penalty + n-gram blocking — `beam_size=4`、`length_penalty=1.0`、`no_repeat_ngram_size=3`。
- **Pre-norm 實驗** (失敗，看下面)。
- **吞吐量優化** — BF16 autocast、TF32 matmul、fused AdamW、`pin_memory=True` + `persistent_workers=True`、generate loop 用預先分配好的 GPU tensor。

## 方法細節

### 架構掃描
| Decoder 層數 | 備註 | 分數 |
|---|---|---|
| 12 (預設) | 太早 overfit | ~0.13 |
| 6 | 跟 4 差不多 | ~ |
| **4 + 解凍 encoder 後 6 層 + FFN×4** | capacity / regularization 最好的平衡 | **0.16** |

預設 12 層 decoder 把 capacity 都拿去記憶而不是 generalization。「縮 decoder + 解凍 encoder + 加寬 FFN」是用 depth 換 representational adaptation。

### Scheduled sampling 為什麼沒用
Scheduled sampling 假設模型已經學會生出「合理」的 token，再強迫它對自己的錯誤產生 robustness。但我這邊 val PPL 一直卡在 120 以上，模型自己生的 token 太爛，餵回去只會加速發散。要等 PPL 降到 3-4 那種範圍 SS 才會幫忙。

### Pre-norm 為什麼變差
把 decoder layer 改成 `Norm → Attn → Add` (pre-LN)，預期梯度傳遞會比較順、訓練比較穩定。結果 PPL 衝到 160+。Pre-LN 讓 residual stream 不被 normalize，這個設計適合「從零開始訓練的深層 stack」 — 但我這邊是 **post-LN 的 pretrained encoder** 餵給 decoder，pre-LN 改完之後兩邊不對齊，gradient scaling 整個壞掉。最後改回 post-norm。

問瑋琛是說我中了「把 LayerNorm 放在 Residual Add 前面自以為穩定，其實偷偷破壞 Gradient Flow」這項超級扣分行為。

### Beam search 為什麼沒用
Beam search 是用「全域比較好的序列」換掉「local greedy 決策」，但這只在 per-token 機率分佈夠 sharp、「次佳」token 排序有意義的時候才有用。我這邊 PPL > 120，per-token 分佈接近 uniform，beam search 多看的選項都是 noise。Greedy decoding (sampling 關掉) 才是這個情況下最好的 decoder。

## 取捨跟沒成功的嘗試

- **Scheduled sampling** — 在 PPL 還很高的時候用，太早。
- **Pre-norm** — 跟 post-LN 的 pretrained encoder 不相容。
- **Beam search** — 要等模型本身夠 sharp 才有用。
- **GPU 優化提升不大** — BF16/TF32/fused/pinning 大概省 10–20% 的 epoch 時間，但對 accuracy 沒影響。

頭條教訓：base model 還沒訓好的時候，那些標準的 decoding/training-curriculum 技巧都救不回來。先把 PPL 降下來再說。

## 檔案

- `Lab6.ipynb` — 完整 pipeline (model 組裝、訓練 loop、generate)
- `data_utils.py` — dataset、collation
- `transformer/` — encoder/decoder 各層 (Models、Layers、SubLayers、Const)
