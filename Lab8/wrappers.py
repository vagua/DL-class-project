import numpy as np
import gymnasium as gym
import retro
from collections import deque
import cv2
from stable_baselines3.common.monitor import Monitor # 記得 import

# =========================
# 1) 極速影像處理 (OpenCV 版)
# =========================
class FastPreprocessWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.width = 84
        self.height = 84
        low = np.full((1, self.height, self.width), -1.0, dtype=np.float32)
        high = np.full((1, self.height, self.width), 1.0, dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, frame):
        if frame.shape[-1] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        frame = frame[:, :, None]
        frame = frame.transpose(2, 0, 1)
        frame = frame.astype(np.float32) / 255.0
        frame = (frame - 0.5) / 0.5
        return frame


# =========================
# 2) 動作映射
# =========================
class DiscreteActionWrapper(gym.ActionWrapper):
    def __init__(self, env, combos):
        super().__init__(env)
        self.buttons = list(env.unwrapped.buttons)
        self.button_to_idx = {b: i for i, b in enumerate(self.buttons)}
        self.combos = combos
        self.action_space = gym.spaces.Discrete(len(combos))
        self._mapped = []
        n = env.action_space.n
        for keys in combos:
            a = np.zeros(n, dtype=np.int8)
            for k in keys:
                if k in self.button_to_idx:
                    a[self.button_to_idx[k]] = 1
            self._mapped.append(a)

    def action(self, act):
        return self._mapped[int(act)].copy()


# =========================
# 3) 跳幀 (Frame Skip)
# =========================
class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        obs = None
        terminated = False
        truncated = False
        info = {}

        for i in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                break

        # ❗❗❗ 不累積 reward
        return obs, reward, terminated, truncated, info



# =========================
# 4) Frame Stack
# =========================
class FrameStackWrapper(gym.Wrapper):
    def __init__(self, env, k: int = 4):
        super().__init__(env)
        self.k = int(k)
        self.frames = deque(maxlen=self.k)
        img_space = env.observation_space["image"]
        c, h, w = img_space.shape
        self.observation_space = gym.spaces.Dict({
            "image": gym.spaces.Box(
                low=img_space.low.min(), high=img_space.high.max(),
                shape=(c * self.k, h, w), dtype=img_space.dtype
            ),
            "scalars": env.observation_space["scalars"],
        })

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.k):
            self.frames.append(obs["image"])
        return self._get_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs["image"])
        return self._get_obs(obs), reward, terminated, truncated, info
        
    def _get_obs(self, obs):
        new_obs = dict(obs)
        new_obs["image"] = np.concatenate(list(self.frames), axis=0)
        return new_obs


# =========================
# 5) 讀取 RAM (修復溢位問題)
# =========================
class ExtraInfoWrapper(gym.Wrapper):
    # RAM Addresses
    X_POS_LOW, X_POS_HIGH = 0x0094, 0x0095
    Y_POS_LOW, Y_POS_HIGH = 0x0096, 0x0097
    TIMER_H, TIMER_T, TIMER_O = 0x0F31, 0x0F32, 0x0F33
    POWERUP = 0x0019
    # Sprites
    SPR_STATUS = 0x14C8
    SPR_XL, SPR_XH = 0x00E4, 0x14E0
    SPR_YL, SPR_YH = 0x00D8, 0x14D4

    def __init__(self, env, near_radius=80):
        super().__init__(env)
        self._episode_start_x = None
        self.near_radius = near_radius

    def _read_u16(self, ram, low, high):
        # [關鍵修正] 強制轉型為 Python int，防止 uint8 減法溢位
        return (int(ram[high]) << 8) | int(ram[low])

    def _count_near_sprites(self, ram, mx, my):
        cnt = 0
        r = self.near_radius
        for i in range(12):
            if ram[self.SPR_STATUS + i] == 0: continue
            
            # 這裡讀出來已經是安全的 int 了
            sx = self._read_u16(ram, self.SPR_XL + i, self.SPR_XH + i)
            sy = self._read_u16(ram, self.SPR_YL + i, self.SPR_YH + i)
            
            # int 減法是安全的，不會 overflow
            if abs(sx - mx) <= r and abs(sy - my) <= r:
                cnt += 1
        return cnt

    def _inject_extra(self, info):
        ram = self.env.unwrapped.get_ram()
        if ram is None: return info

        # X Pos (轉 int)
        x_world = self._read_u16(ram, self.X_POS_LOW, self.X_POS_HIGH)
        if self._episode_start_x is None: self._episode_start_x = x_world
        
        # 安全減法
        info["x_pos"] = max(0, x_world - self._episode_start_x)
        
        info["powerup"] = int(ram[self.POWERUP])
        info["time_left"] = int(ram[self.TIMER_H])*100 + int(ram[self.TIMER_T])*10 + int(ram[self.TIMER_O])
        
        # Y Pos
        y_world = self._read_u16(ram, self.Y_POS_LOW, self.Y_POS_HIGH)
        
        # Count Sprites
        info["near_sprites"] = self._count_near_sprites(ram, x_world, y_world)
        
        return info

    def reset(self, **kwargs):
        self._episode_start_x = None
        obs, info = self.env.reset(**kwargs)
        return obs, self._inject_extra(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, self._inject_extra(info)


# =========================
# 6) Aux Obs (Scalars)
# =========================
class AuxObservationWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Dict({
            "image": env.observation_space,
            "scalars": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(2,), dtype=np.float32),
        })
        self._step_count = 0

    def _make_obs(self, obs, info):
        time_feat = np.clip(float(info.get("time_left", 0)) / 300.0, 0, 1)
        step_feat = np.clip(self._step_count / 18000.0, 0, 1)
        return {"image": obs, "scalars": np.array([step_feat, time_feat], dtype=np.float32)}

    def reset(self, **kwargs):
        self._step_count = 0
        obs, info = self.env.reset(**kwargs)
        return self._make_obs(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_count += 1
        return self._make_obs(obs, info), reward, terminated, truncated, info


# =========================
# 7) Reward (安全計算版)
# =========================
class RewardOverrideWrapper(gym.Wrapper):
    def __init__(self, env, win_reward=50.0):
        super().__init__(env)
        self.win_reward = win_reward
        
        # 狀態追蹤
        self._prev_score = 0
        self._prev_coins = 0
        self._prev_x = 0
        self._far_x = 0
        
        # 停滯偵測
        self._stuck_steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # 初始化追蹤器
        self._prev_score = info.get("score", 0)
        self._prev_coins = info.get("coins", 0)
        self._prev_x = info.get("x_pos", 0)
        self._far_x = self._prev_x
        self._stuck_steps = 0
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        if not isinstance(info, dict): info = {}

        # ----------------------------------------------------------------------
        # 1. 計算基礎變量
        # ----------------------------------------------------------------------
        x_pos = info.get("x_pos", 0)
        score = info.get("score", 0)
        coins = info.get("coins", 0)
        
        dx = x_pos - self._prev_x           # 當前速度
        d_far = x_pos - self._far_x         # 是否突破最遠紀錄
        
        score_delta = score - self._prev_score
        coin_delta = coins - self._prev_coins

        # 更新歷史狀態
        self._prev_x = x_pos
        self._prev_score = score
        self._prev_coins = coins
        
        if x_pos > self._far_x:
            self._far_x = x_pos
            self._stuck_steps = 0  # 有突破就不算卡住

        # ----------------------------------------------------------------------
        # 2. 獎勵計算 (核心邏輯)
        # ----------------------------------------------------------------------
        reward = 0.0

        # A. 進度獎勵 (Progress)
        # 只要有突破最遠距離，給予正回饋
        if d_far > 0:
            reward += d_far * 1.0
            
        # B. 動能獎勵 (Velocity) - 來自 V2 的精髓
        # 即使沒有突破最遠紀錄，只要往右跑也給一點點分 (0.1倍)
        # 這能鼓勵 Agent 稍微後退助跑，或在卡住時嘗試移動
        if dx > 0:
            reward += dx * 0.1

        # C. 殺怪與得分獎勵 (Score) - 來自 V3 的精髓
        # 遊戲中踩死一隻怪通常 +100 或 +200 分
        # 我們將其縮小，變成 +2.5 或 +5.0 的獎勵
        if score_delta > 0:
            reward += score_delta * 0.025 

        # D. 金幣獎勵 (Coins)
        # 吃金幣引導它去跳平台
        if coin_delta > 0:
            reward += coin_delta * 5.0

        # E. 停滯懲罰 (Stuck Penalty)
        # 如果 x 沒變大，計數器 +1
        if x_pos <= self._far_x:
            self._stuck_steps += 1
        
        # 卡住超過 2 秒 (約 120 steps)，開始每一步微扣分
        # 逼它亂動，而不是發呆
        if self._stuck_steps > 120:
            reward -= 0.1

        # F. 死亡懲罰 (Death) - 關鍵修正！
        # 絕對不能設 -100。設 -5 就好。
        # 邏輯：死掉很痛，但只相當於倒退 5 步的距離。
        # 這樣 Agent 敢於為了前面的金幣(+5) 或殺怪(+5) 去冒險。
        if info.get("death", False):
            reward -= 50.0
            terminated = True # 死掉直接重來

        # G. 通關獎勵 (Win)
        if terminated and info.get("level_end", False):
            # 剩餘時間加分 (來自 V3)
            time_left = info.get("time_left", 0)
            time_bonus = time_left * 0.5  # 不需要乘 50 那麼大，0.5 夠了
            
            reward += self.win_reward + time_bonus
            print(f"🎉 Level Clear! Bonus: {reward}")

        # ----------------------------------------------------------------------
        # 3. 數值縮放 (Normalization)
        # ----------------------------------------------------------------------
        # 最後除以 10，讓 PPO 的 Value Network 比較好收斂
        # 這樣 step reward 大約落在 -0.5 ~ +1.0 之間
        return obs, reward / 10.0, terminated, truncated, info
    
    
# =========================
# 8) Env Factory
# =========================
def make_combos_for_env(env):
    combos = [
        [],                       # 0: NOOP (發呆)
        ["RIGHT"],                # 1: 走右
        ["RIGHT", "A"],           # 2: 右 + 旋轉跳
        ["RIGHT", "B"],           # 3: 右 + 跳
        ["RIGHT", "Y"],           # 4: 右 + 加速 (跑步)
        ["RIGHT", "Y", "B"],      # 5: 右 + 衝刺跳 (過大坑必備!!!)
        ["A"],                    # 6: 原地旋轉
        ["LEFT"],                 # 7: 走左 (有時候需要後退助跑)
        ["DOWN"],                 # 8: 下蹲
    ]
    return combos

class LifeTerminationWrapper(gym.Wrapper):
        def __init__(self, env): super().__init__(env); self._prev_lives = None
        def reset(self, **kwargs): obs, info = self.env.reset(**kwargs); self._prev_lives = info.get("lives"); return obs, info
        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            lives = info.get("lives")
            if lives is not None and self._prev_lives is not None and lives < self._prev_lives:
                terminated = True; info["death"] = True
            self._prev_lives = lives
            return obs, reward, terminated, truncated, info

def make_base_env(game, state):
    env = retro.make(game=game, state=state, render_mode="rgb_array")
    combos = make_combos_for_env(env)

    env = SkipFrame(env, skip=4)
    env = FastPreprocessWrapper(env)
    env = DiscreteActionWrapper(env, combos)
    env = ExtraInfoWrapper(env)

    env = LifeTerminationWrapper(env)
    env = RewardOverrideWrapper(env)

    env = Monitor(env)
    env = AuxObservationWrapper(env)
    env = FrameStackWrapper(env, k=4)

    return env