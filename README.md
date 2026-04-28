# Deep Learning 課程作業集

研究所深度學習課程的六個 project，涵蓋 CV、NLP、生成模型、強化學習。每個作業都是從課程提供的 scaffold 開始，我實作的部分都在 notebook 的 `TODO` 區塊裡，並整理在各 project 的 README。

四個 lab 有 Kaggle 班級競賽，名次：**1st / 4th / 4th / 2nd** (Lab5、Lab4、Lab3、Lab7)。

## Project 總覽

| Project | 主題 | 架構 | 成績 | Kaggle 排名 |
|---|---|---|---|---|
| [Lab3](Lab3/) | 五類花卉分類 + Semi-supervised | 自製 MobileViT-UltraLite + Pseudo-labeling | Val 0.885 / Public 0.879 | 4 / 15 |
| [Lab4](Lab4/) | 病理影像語意分割 (BCSS) | UNet (5 stage, 64→2048) + Focal/Dice + 後處理 | mIoU 0.53 | 4 / 15 |
| [Lab5](Lab5/) | 物件偵測 (Pascal VOC 風格) | YOLOv3 head + ResNet50 backbone + Mosaic/Mixup | mAP 0.7504 | **1 / 15** |
| [Lab6](Lab6/) | 抽象式摘要 | Pretrained encoder + Transformer decoder | Public 0.16065 | — |
| [Lab7](Lab7/) | 影像生成 | SN-GAN vs WGAN vs DDPM | FID 38.32 (SN-GAN) | **2 / 14** |
| [Lab8](Lab8/) | 強化學習 (Super Mario) | PPO + 自訂 CNN policy + reward shaping | Mean reward 160 | — |

## Skills

- **框架**：PyTorch、torchvision、Stable-Baselines3、Albumentations
- **電腦視覺**：CNN/ViT 混合架構、語意分割、物件偵測、Grad-CAM
- **NLP**：Transformer encoder-decoder、scheduled sampling、beam search、layer-wise LR
- **生成模型**：GAN 訓練穩定性 (spectral norm、hinge loss)、DDPM noise scheduling
- **強化學習**：PPO、自訂 Gym wrappers、reward shaping、frame stacking
- **工程優化**：Mixed precision (BF16/TF32)、fused optimizer、TTA、ensembling、semi-supervised pseudo-labeling

## 資料夾結構

```
.
├── Lab3/                 花卉分類 + semi-supervised
├── Lab4/                 BCSS 語意分割
├── Lab5/                 YOLOv3 物件偵測
├── Lab6/                 Transformer 摘要
├── Lab7/                 GAN + DDPM 影像生成
├── Lab8/                 PPO Mario 強化學習
└── README.md
```

每個子資料夾都有自己的 README，包含任務描述、實作內容、設計取捨，跟「哪些嘗試沒有成功」。

## 給讀者的說明

- 這些是課程作業。每個 project 的「實作內容」段落區分我寫的部分跟課程提供的 scaffold。模型架構、訓練 loop、augmentation pipeline、loss function、評估邏輯這些被標記出來的區段都是我自己寫的。
- 訓練好的權重檔、資料集、notebook output 都用 `.gitignore` 排除掉。重新執行 notebook 可以重現報告中的數字 (受 random seed 影響)。
