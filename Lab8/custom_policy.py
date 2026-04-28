from typing import Any, Optional, Union, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
# 雖然不需要 timm 了，但為了避免你其他地方有 import error，保留 import
import timm 
from gymnasium import spaces
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import FloatSchedule, explained_variance

class VisionBackboneExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Box):
        # 預期輸入通常是 (C, H, W)，例如 (4, 84, 84)
        super().__init__(observation_space, features_dim=512)
        
        n_input_channels = observation_space.shape[0]

        # 定義經典的 Nature CNN 架構 (DeepMind Atari)
        # 適合處理 84x84 的輸入
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )

        # 計算 Flatten 後的維度
        with torch.no_grad():
            sample = torch.zeros((1,) + observation_space.shape)
            n_flatten = self.cnn(sample).shape[1]

        # 最後接一層 Linear 輸出 512 維特徵
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, 512),
            nn.ReLU()
        )
        
        self._features_dim = 512

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # 確保輸入是 float32
        if observations.dtype != torch.float32:
            observations = observations.float()
            
        return self.linear(self.cnn(observations))


class VisionScalarExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict):
        assert isinstance(observation_space, spaces.Dict), "VisionScalarExtractor expects a Dict observation space"
        image_space = observation_space["image"]
        scalar_space = observation_space["scalars"]
        super().__init__(observation_space, features_dim=1)
        
        self.image_extractor = VisionBackboneExtractor(image_space)
        scalar_dim = int(np.prod(scalar_space.shape))
        
        # 簡單的 MLP 處理純量特徵
        self.scalar_net = nn.Sequential(
            nn.Linear(scalar_dim, 64),
            nn.ReLU()
        )
        
        # 最終特徵維度 = 512 (CNN) + 64 (Scalar)
        self._features_dim = self.image_extractor.features_dim + 64

    def forward(self, observations: Dict[str, torch.Tensor]) -> torch.Tensor:
        img = observations["image"]
        sc = observations["scalars"]
        
        # 確保型別正確
        if img.dtype != torch.float32: img = img.float()
        if sc.dtype != torch.float32: sc = sc.float()
            
        image_feats = self.image_extractor(img)
        scalar_feats = self.scalar_net(sc)
        return torch.cat([image_feats, scalar_feats], dim=1)


class VisionBackbonePolicy(ActorCriticPolicy):
    def __init__(self, *args: Any, **kwargs: Any):
        kwargs["features_extractor_class"] = VisionScalarExtractor
        super().__init__(*args, **kwargs)
        
class CustomPPO(OnPolicyAlgorithm):
    def __init__(
        self,
        policy: Union[str, type[ActorCriticPolicy]],
        env: Union[GymEnv, str],
        learning_rate: Union[float, Schedule] = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: Union[float, Schedule] = 0.2,
        normalize_advantage: bool = True,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        kl_coef: float = 0.0,
        max_grad_norm: float = 0.5,
        use_sde: bool = False,
        sde_sample_freq: int = -1,
        rollout_buffer_class: Optional[type[RolloutBuffer]] = None,
        rollout_buffer_kwargs: Optional[dict[str, Any]] = None,
        stats_window_size: int = 100,
        tensorboard_log: Optional[str] = None,
        policy_kwargs: Optional[dict[str, Any]] = None,
        verbose: int = 0,
        seed: Optional[int] = None,
        device: Union[torch.device, str] = "cuda:0",
        _init_setup_model: bool = True,
    ):
        super().__init__(
            policy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            use_sde=use_sde,
            sde_sample_freq=sde_sample_freq,
            rollout_buffer_class=rollout_buffer_class,
            rollout_buffer_kwargs=rollout_buffer_kwargs,
            stats_window_size=stats_window_size,
            tensorboard_log=tensorboard_log,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=device,
            seed=seed,
            _init_setup_model=_init_setup_model,
            supported_action_spaces=(
                spaces.Box,
                spaces.Discrete,
                spaces.MultiDiscrete,
                spaces.MultiBinary,
            ),
        )
        if normalize_advantage:
            assert batch_size > 1, "Cannot normalize advantage with batch_size=1"
        if self.env is not None:
            buffer_size = self.env.num_envs * self.n_steps
            assert buffer_size > 1 or (
                not normalize_advantage
            ), f"`n_steps * n_envs` must be greater than 1. Currently n_steps={self.n_steps} and n_envs={self.env.num_envs}"
            
            untruncated_batches = buffer_size // batch_size
            if buffer_size % batch_size > 0:
                warnings.warn(
                    f"You have specified a mini-batch size of {batch_size},"
                    f" but because the `RolloutBuffer` is of size `n_steps * n_envs = {buffer_size}`,"
                    f" after every {untruncated_batches} untruncated mini-batches,"
                    f" there will be a truncated mini-batch of size {buffer_size % batch_size}\n"
                    f"We recommend using a `batch_size` that is a factor of `n_steps * n_envs`.\n"
                    f"Info: (n_steps={self.n_steps} and n_envs={self.env.num_envs})"
                )
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.clip_range = clip_range
        self.normalize_advantage = normalize_advantage
        self.kl_coef = kl_coef

    def _current_clip_range(self) -> float:
        if callable(self.clip_range):
            return float(self.clip_range(self._current_progress_remaining))
        return float(self.clip_range)

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        continue_training = True
        
        # 取得當前的 clip range (如果是 schedule 的話會變動)
        clip_range_now = self._current_clip_range()

        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()
                
                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                
                # Normalize advantage
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                    
                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                
                # Clipped Surrogate Loss
                surr1 = advantages * ratio
                surr2 = advantages * torch.clamp(ratio, 1 - clip_range_now, 1 + clip_range_now)
                policy_loss = -torch.min(surr1, surr2).mean()
                
                pg_losses.append(policy_loss.item())
                clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_range_now).float()).item()
                clip_fractions.append(clip_fraction)
                values_pred = values
                
                # Value Loss
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())
                
                # Entropy Loss
                if entropy is None:
                    entropy_loss = -torch.mean(-log_prob)
                else:
                    entropy_loss = -torch.mean(entropy)
                entropy_losses.append(entropy_loss.item())
                
                # KL Divergence
                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = torch.mean((torch.exp(log_ratio) - 1) - log_ratio)
                    approx_kl_divs.append(approx_kl_div.item())

                if self.kl_coef == 0:
                    loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                else:
                    loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + self.kl_coef * approx_kl_div
                
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break
        
        explained_variance_ = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_variance_)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", torch.exp(self.policy.log_std).mean().item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range_now)

    def learn(
        self,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "MyPPO",
        reset_num_timesteps: bool = True,
        progress_bar: bool = True,
    ):
        return super().learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )