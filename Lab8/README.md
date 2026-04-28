# Lab8 — PPO Mario (強化學習)

用 Stable-Baselines3 PPO 訓練 RL agent 玩 *Super Mario World*，自製 CNN policy + 重度工程化的 observation/reward stack。

**成績**：1.3M 步的 checkpoint 平均分數 **160**。能穩定通過預設關卡，但金幣關不太穩定 (有時候連進都不會進去)。

## 實作內容

- **自製 CNN policy** — 3 層 Atari 風格的 conv stack (Conv 8×8/s4 → 4×4/s2 → 3×3/s1)，取代一開始試的 ResNet-18 (env step 太慢)。
- **自訂 Gym wrappers** — 順序很重要，stack 是 `SkipFrame(4) → FastPreprocess → DiscreteAction → ExtraInfoWrapper → LifeTerminationWrapper → RewardOverrideWrapper → Monitor → AuxObservationWrapper → FrameStackWrapper(k=4)`。
- **動作空間設計** — 9 個離散組合，包含 `RIGHT+Y+B` 用來大跳過大坑、`LEFT` 後退助跑、no-op 待機。
- **Reward shaping** (`RewardOverrideWrapper`) — 移動、突破最遠距離、得分、金幣、通關有獎勵；卡住跟死亡有懲罰。
- **PPO 超參調整** — `kl_coef=0`、`ent_coef=0.02`、`clip_range=0.1`、lr 5e-5、n_steps 1024、batch 128、gamma 0.99、gae_lambda 0.95。

## 方法細節

### Observation pipeline
- **輸入**：84×84 灰階、frame skip 4、stack 4 frame → tensor (4, 84, 84)。從原本 224×224 RGB 每 frame 都判斷，改成這樣大概省了 25× 的運算，policy 表現沒下降。
- **CNN**：3 層 conv + Flatten，跟 DeepMind 解 Atari 的設計一樣。

一開始用 pretrained ResNet-18，想說 pretrained feature 應該有幫助 — 確實有，但 env step 吞吐量整個崩掉。3 層 conv 從零開始訓練、跑得快，wall-clock 收斂時間比較好。

### Wrapper 順序 — debug 最久的一段
前幾版 `SkipFrame` 放錯位置，導致 reward shaping 在每個 raw frame 都跑一次，而不是每 4 個決策 frame。結果 policy 跟 value network 完全對不上，loss 一直很高，agent 根本不知道做什麼會真的影響環境。正確順序：skip → preprocess → discretize → info → life/reward → monitor → auxiliary → stack。Reward shaping 必須發生在 `SkipFrame` *之後*，這樣 agent 拿到的 reward 才對應到它真的有採取的動作。

### Reward shaping
主要 signal 是 **突破最遠距離** — 只有第一次經過某個新 x 座標才給獎勵，避免 agent 原地擺盪刷分。死亡是硬懲罰、卡住是軟懲罰。設計上的 bug 是金幣關會把 `x_pos` 重置，所以進去金幣關之後 agent 就喪失梯度方向、行為退化 — 目前 reward 設計的明顯 limitation。

### PPO 超參
- `kl_coef=0` + `ent_coef=0.02` — 關掉 KL regularization 改用 entropy bonus，給 agent 在 Mario 這種 high-variance 環境裡多一點探索。
- `clip_range=0.1` — clip 範圍縮小避免一次吃到太多獎勵或懲罰把 policy 整個搞壞。

即使這樣調好，訓練中還是會有幾個 round 突然崩掉 (1.15M、1.20M、1.25M 三個 checkpoint 都是 3.91 的平均分數)，然後又恢復 (1.30M 有一次評估到 359.51，平均落在 160)。Catastrophic forgetting 還是真實存在的 failure mode，要再防護要靠 LR annealing 或 KL-target adaptive PPO。

## 取捨跟沒成功的嘗試

- **ResNet-18 backbone** — pretrained feature 有幫助，但 env throughput 慢到收斂時間過長。
- **大輸入** (224×224 RGB 每 frame 都看) — 一樣的問題；84×84 灰階 stack 4 完勝。
- **沒考慮關卡轉換的 reward shaping** — agent 在金幣關會卡在刷分行為。
- **Wrapper 順序錯誤** — 沉默殺手；花了好幾版才定位到。

## 檔案

- `Lab8.ipynb` — 訓練 driver
- `custom_policy.py` — `VisionBackbonePolicy` + 3 層 CNN feature extractor
- `wrappers.py` — Gym wrapper stack (SkipFrame、FastPreprocess、DiscreteAction、ExtraInfo、LifeTermination、RewardOverride、AuxObservation、FrameStack)
- `eval.py` — 評估 runner
