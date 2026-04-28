# Lab7 — 影像生成模型 (SN-GAN vs WGAN vs DDPM)

64×64 條件式影像生成，FID 評分。三種架構正面對決：SN-GAN、WGAN、DDPM。

**最佳成績**：SN-GAN **FID 38.32**。DDPM 在同樣的訓練預算下只到 153.25 ｜ Kaggle 班級競賽 **2 / 14**

## 實作內容

- **SN-GAN** (最佳) — DCGAN 風格的 generator (ConvTranspose2d → BN → ReLU 把 noise 一路放大到 64×64)，discriminator 的 conv 都包 spectral_norm + LeakyReLU，hinge loss、Adam。
- **WGAN baseline** — generator 拓撲一樣，discriminator 用標準 conv + Wasserstein loss、RMSprop。
- **DDPM baseline** — 簡化版 UNet + sinusoidal time embedding，1000 步線性噪聲排程 (β_start=0.0001 → β_end=0.02)，預測噪聲的 MSE loss，採完整 T 步反向 sampling。
- **D:G 更新比例實驗** — 試了 SN-GAN 上的 5:1 (D 更新 5 次 G 才更新 1 次)。

## 方法細節

### 為什麼選 SN-GAN 而不是 WGAN
WGAN 直接最小化兩個分佈的距離，discriminator 像是「critic」要無上限地拉開真假分數。Spectral normalization 把每一層的 Lipschitz constant 卡住，所以 discriminator 自己會限制自己。配上 hinge loss，真實圖片分數 >1 或假圖片分數 <-1 之後 discriminator 就停止產生梯度，generator 接到的更新比較乾淨、規律。實際上訓練更快、更穩，生成品質也明顯比較銳利。

### Generator
```
noise (z) → ConvTranspose2d → BN → ReLU  (4×4)
         → ConvTranspose2d → BN → ReLU  (8×8)
         → ConvTranspose2d → BN → ReLU  (16×16)
         → ConvTranspose2d → BN → ReLU  (32×32)
         → ConvTranspose2d → Tanh       (64×64)
```

### Discriminator
```
image → spectral_norm(Conv2d) → LeakyReLU(0.2)   (32×32)
      → spectral_norm(Conv2d) → LeakyReLU(0.2)   (16×16)
      → spectral_norm(Conv2d) → LeakyReLU(0.2)   (8×8)
      → spectral_norm(Conv2d) → LeakyReLU(0.2)   (4×4)
      → spectral_norm(Conv2d)                    (1)
```

### DDPM 細節
簡化版 UNet 加 skip connection 保留空間細節 — 輸入一張噪聲圖、輸出一張預測噪聲圖、大小不變。`alphas_cumprod` 這個技巧讓我們可以直接用公式算第 t 步的噪聲圖，不用 forward chain 跑 T 次 — 對訓練 throughput 很重要。Sampling 還是要走完整 T 步反向 loop。

## 取捨跟沒成功的嘗試

- **5:1 D:G 更新比例** *傷害* SN-GAN 的表現。直覺：spectral norm 已經把 discriminator 的單步 capacity 限制好，多給 5 倍更新只會讓 D 衝得比 G 還快、generator 跟不上。WGAN-GP 需要這個比例，SN-GAN 不需要。
- **DDPM 在這個訓練預算下** 就是比較難 train。如果有更多 step 跟更深的 UNet (或用 DDIM 風格 sampling) 差距會縮小，但固定預算下 SN-GAN 完勝。

## 檔案

- `Lab7.ipynb` — SN-GAN + WGAN 訓練跟評估
- `ddpm/ddpm.ipynb` — DDPM 訓練、sampling、FID

訓練好的權重檔 (`*.pth`) 都被 gitignore 排除掉。
