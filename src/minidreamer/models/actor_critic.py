from __future__ import annotations

import copy
import math
from typing import Any, TYPE_CHECKING

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from minidreamer.models.norms import hidden_layers, critic_options, symexp, twohot_encode
from torch.distributions import Categorical

from minidreamer.models.rssm import RSSMState, stochastic_dim
from minidreamer.models.world_model import WorldModel

if TYPE_CHECKING:
    from minidreamer.models.exploration import LatentDisagreementEnsemble


def _build_mlp(in_dim: int, out_dim: int, hidden_dim: int, num_layers: int, mlp_norm: str = "none", mlp_activation: str = "elu") -> nn.Sequential:
    if in_dim <= 0:
        raise ValueError(f"in_dim must be > 0, got {in_dim}.")
    if out_dim <= 0:
        raise ValueError(f"out_dim must be > 0, got {out_dim}.")
    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}.")
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")

    layers: list[nn.Module] = []
    curr_dim = in_dim
    for _ in range(num_layers):
        layers.extend(hidden_layers(curr_dim, hidden_dim, mlp_norm, mlp_activation))
        curr_dim = hidden_dim
    layers.append(nn.Linear(curr_dim, out_dim))
    return nn.Sequential(*layers)


def _sorted_quantile(values: torch.Tensor, q: float) -> torch.Tensor:
    """Device-portable linear-interpolation quantile (CPU/CUDA/MPS safe)."""
    flat = values.detach().reshape(-1).float()
    n = flat.numel()
    if n == 0:
        return torch.zeros((), dtype=torch.float32, device=values.device)
    if n == 1:
        return flat[0]
    sorted_vals, _ = torch.sort(flat)
    pos = float(q) * (n - 1)
    low_idx = int(math.floor(pos))
    high_idx = min(n - 1, low_idx + 1)
    frac = pos - low_idx
    return sorted_vals[low_idx] * (1.0 - frac) + sorted_vals[high_idx] * frac


class DiscreteActor(nn.Module):
    """Discrete policy head operating on latent RSSM features [deter, stoch]."""

    def __init__(
        self,
        feature_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        unimix: float = 0.01,
        mlp_norm: str = "none",
        mlp_activation: str = "elu",
    ) -> None:
        super().__init__()
        if unimix < 0.0 or unimix > 1.0:
            raise ValueError(f"unimix must be in [0, 1], got {unimix}.")
        self.feature_dim = int(feature_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.unimix = float(unimix)
        self.net = _build_mlp(
            in_dim=self.feature_dim,
            out_dim=self.action_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            mlp_norm=mlp_norm, mlp_activation=mlp_activation,
        )

    def logits(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)

    def forward(self, feat: torch.Tensor) -> Categorical:
        logits = self.net(feat)
        if self.unimix > 0.0:
            probs = torch.softmax(logits, dim=-1)
            probs = (1.0 - self.unimix) * probs + (self.unimix / float(self.action_dim))
            return Categorical(probs=probs)
        return Categorical(logits=logits)

    def act(self, feat: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        with torch.no_grad():
            dist = self.forward(feat)
            if deterministic:
                return torch.argmax(dist.probs, dim=-1)
            return dist.sample()


class ValueCritic(nn.Module):
    """Scalar state-value MLP operating on latent RSSM features [deter, stoch]."""

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        mlp_norm: str = "none",
        mlp_activation: str = "elu",
        critic_type: str = "mse",
        critic_num_bins: int = 255,
        critic_symlog_low: float = -20.0,
        critic_symlog_high: float = 20.0,
    ) -> None:
        super().__init__()
        critic_num_bins, critic_symlog_low, critic_symlog_high = critic_options(
            critic_type, critic_num_bins, critic_symlog_low, critic_symlog_high)
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.net = _build_mlp(
            in_dim=self.feature_dim,
            out_dim=1 if critic_type == "mse" else critic_num_bins,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            mlp_norm=mlp_norm, mlp_activation=mlp_activation,
        )

        self.critic_type = critic_type
        self.max_abs = max(abs(critic_symlog_low), abs(critic_symlog_high))
        if critic_type == "twohot":
            self.register_buffer("bins", torch.linspace(critic_symlog_low, critic_symlog_high, critic_num_bins, dtype=torch.float32))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def predict_logits(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if self.critic_type == "mse":
            return self.net(feat).squeeze(-1)
        return self.decode_logits(self.predict_logits(feat), out_dtype=feat.dtype)

    def decode_logits(self, logits: torch.Tensor, *, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Decode a two-hot distribution into finite real-space values."""
        probs = torch.softmax(logits.float(), dim=-1)
        # Centering the uniform component avoids reduction roundoff at zero init.
        uniform = 1.0 / self.bins.numel()
        midpoint = (self.bins[0] + self.bins[-1]) / 2
        value = ((probs - uniform) * self.bins).sum(-1) + midpoint
        return symexp(value, max_abs=self.max_abs, dtype=out_dtype)

    def compute_loss(self, features, targets, weights):
        """Weighted loss; legacy MSE rollouts retain their separate half-mean scaling."""
        if self.critic_type == "mse":
            errors = (self(features) - targets.detach()).pow(2)
            return (weights * errors).sum() / weights.sum().clamp_min(1.0)
        return self.compute_loss_from_logits(self.predict_logits(features), targets, weights)

    def compute_loss_from_logits(self, logits, targets, weights):
        """Compute weighted two-hot cross-entropy without repeating the MLP."""
        target_probs = twohot_encode(targets.detach(), self.bins)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        errors = -(target_probs * log_probs).sum(-1)
        return (weights * errors).sum() / weights.sum().clamp_min(1.0)


def compute_lambda_returns(
    rewards: torch.Tensor,
    values: torch.Tensor,
    continues: torch.Tensor,
    lambda_: float = 0.95,
) -> torch.Tensor:
    """Compute exact Dreamer backward lambda-returns over imagined horizon H.

    Args:
        rewards: Predicted rewards with shape [H, ...] (r_t for transition s_t -> s_{t+1}).
        values: State values with shape [H+1, ...] (V(s_0..s_H)) or [H, ...] (V(s_1..s_H)).
        continues: Discounted continuation weights with shape [H, ...] (gamma * (1 - done_prob)).
        lambda_: GAE/lambda-return mixing parameter in [0, 1].

    Returns:
        Lambda returns V_lambda with shape [H, ...].
    """
    if rewards.dim() < 1 or rewards.shape[0] < 1:
        raise ValueError(f"Expected rewards with horizon >= 1 along dim 0, got shape {tuple(rewards.shape)}.")
    if continues.shape != rewards.shape:
        raise ValueError(
            f"continues shape {tuple(continues.shape)} must match rewards shape {tuple(rewards.shape)}."
        )
    if lambda_ < 0.0 or lambda_ > 1.0:
        raise ValueError(f"lambda_ must be in [0, 1], got {lambda_}.")

    horizon = rewards.shape[0]
    if values.shape[0] == horizon + 1 and values.shape[1:] == rewards.shape[1:]:
        next_values = values[1:]
    elif values.shape == rewards.shape:
        next_values = values
    else:
        raise ValueError(
            f"Expected values shape {(horizon + 1, *rewards.shape[1:])} or {tuple(rewards.shape)}, "
            f"got {tuple(values.shape)}."
        )

    returns: list[torch.Tensor] = [torch.empty(0, device=rewards.device, dtype=rewards.dtype)] * horizon
    next_return = rewards[-1] + continues[-1] * next_values[-1]
    returns[-1] = next_return
    for t in range(horizon - 2, -1, -1):
        bootstrap = (1.0 - lambda_) * next_values[t] + lambda_ * next_return
        next_return = rewards[t] + continues[t] * bootstrap
        returns[t] = next_return
    return torch.stack(returns, dim=0)


def compute_alive_weights(continues: torch.Tensor) -> torch.Tensor:
    """Compute detached cumulative continuation weights w_0 = 1.0, w_t = prod_{j < t} continues[j]."""
    if continues.dim() < 1 or continues.shape[0] < 1:
        raise ValueError(f"Expected continues with horizon >= 1 along dim 0, got shape {tuple(continues.shape)}.")
    detached = continues.detach()
    ones = torch.ones_like(detached[:1])
    if detached.shape[0] == 1:
        return ones
    return torch.cumprod(torch.cat([ones, detached[:-1]], dim=0), dim=0)


def extract_start_states(
    states: list[RSSMState],
    mask: torch.Tensor | None = None,
    max_states: int | None = None,
    rng: np.random.Generator | None = None,
) -> RSSMState:
    """Flatten valid detached posterior states from WorldModel.observe_sequence into a batch of start states.

    Given states of length T+1 (for obs[:, 0..T]) and transition mask [B, T], selects states[0..T-1]
    where mask > 0.5 (strictly valid non-terminal pre-action states).
    """
    if not states:
        raise ValueError("states must be non-empty.")
    if len(states) > 1:
        candidate_states = states[:-1]
    else:
        candidate_states = states

    stacked = RSSMState.stack([s.detach() for s in candidate_states], dim=1)
    flat = stacked.map(lambda v: v.reshape(-1, *v.shape[2:]))
    if mask is not None:
        valid = mask.detach().reshape(-1) > 0.5
        flat = flat[valid] if bool(valid.any().item()) else states[0].detach()
    flat_deter = flat.deter
    total_states = flat_deter.shape[0]
    if max_states is not None and max_states > 0 and total_states > max_states:
        if rng is not None:
            chosen = torch.as_tensor(
                rng.choice(total_states, size=max_states, replace=False),
                dtype=torch.long,
                device=flat_deter.device,
            )
        else:
            chosen = torch.randperm(total_states, device=flat_deter.device)[:max_states]
        flat = flat[chosen]
    return flat.detach()


class DreamerActorCritic(nn.Module):
    """Latent Actor-Critic with EMA target critic and DreamerV3-style return-scale normalization."""

    def __init__(
        self,
        feature_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        unimix: float = 0.01,
        ema_decay: float = 0.98,
        return_ema_decay: float = 0.99,
        return_scale_min: float = 1.0,
        discount: float = 0.99,
        lambda_: float = 0.95,
        entropy_coef: float = 3e-3,
        horizon: int = 15,
        imagine_sample: bool = True,
        mlp_norm: str = "none",
        mlp_activation: str = "elu",
        critic_type: str = "mse",
        critic_num_bins: int = 255,
        critic_symlog_low: float = -20.0,
        critic_symlog_high: float = 20.0,
    ) -> None:
        super().__init__()
        critic_num_bins, critic_symlog_low, critic_symlog_high = critic_options(
            critic_type, critic_num_bins, critic_symlog_low, critic_symlog_high)
        if ema_decay < 0.0 or ema_decay > 1.0:
            raise ValueError(f"ema_decay must be in [0, 1], got {ema_decay}.")
        if return_ema_decay < 0.0 or return_ema_decay > 1.0:
            raise ValueError(f"return_ema_decay must be in [0, 1], got {return_ema_decay}.")
        if return_scale_min <= 0.0:
            raise ValueError(f"return_scale_min must be > 0, got {return_scale_min}.")
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")

        self.feature_dim = int(feature_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.unimix = float(unimix)
        self.ema_decay = float(ema_decay)
        self.return_ema_decay = float(return_ema_decay)
        self.return_scale_min = float(return_scale_min)
        self.discount = float(discount)
        self.lambda_ = float(lambda_)
        self.entropy_coef = float(entropy_coef)
        self.horizon = int(horizon)
        self.imagine_sample = bool(imagine_sample)

        self.actor = DiscreteActor(
            feature_dim=self.feature_dim,
            action_dim=self.action_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            mlp_norm=mlp_norm, mlp_activation=mlp_activation,
            unimix=self.unimix,
        )
        self.critic = ValueCritic(
            critic_type=critic_type, critic_num_bins=critic_num_bins,
            critic_symlog_low=critic_symlog_low, critic_symlog_high=critic_symlog_high,
            feature_dim=self.feature_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            mlp_norm=mlp_norm, mlp_activation=mlp_activation,
        )
        self.target_critic = copy.deepcopy(self.critic)
        for param in self.target_critic.parameters():
            param.requires_grad_(False)

        self.register_buffer("return_ema_low", torch.zeros((), dtype=torch.float32))
        self.register_buffer("return_ema_high", torch.ones((), dtype=torch.float32))
        self.register_buffer("return_ema_initialized", torch.zeros((), dtype=torch.bool))

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        action_dim: int,
        feature_dim: int | None = None,
    ) -> "DreamerActorCritic":
        model_cfg = config.get("model", {})
        ac_cfg = config.get("actor_critic", {})
        if feature_dim is None:
            feature_dim = int(model_cfg["deter_dim"]) + stochastic_dim(model_cfg)
        return cls(
            feature_dim=feature_dim,
            action_dim=action_dim,
            hidden_dim=int(ac_cfg.get("hidden_dim", 256)),
            num_layers=int(ac_cfg.get("num_layers", 2)),
            unimix=float(ac_cfg.get("unimix", 0.01)),
            ema_decay=float(ac_cfg.get("ema_decay", 0.98)),
            return_ema_decay=float(ac_cfg.get("return_ema_decay", 0.99)),
            return_scale_min=float(ac_cfg.get("return_scale_min", 1.0)),
            discount=float(ac_cfg.get("discount", 0.99)),
            lambda_=float(ac_cfg.get("lambda_", 0.95)),
            entropy_coef=float(ac_cfg.get("entropy_coef", 3e-3)),
            horizon=int(ac_cfg.get("horizon", 15)),
            imagine_sample=bool(ac_cfg.get("imagine_sample", True)),
            **{k: ac_cfg[k] for k in ("mlp_norm", "mlp_activation", "critic_type", "critic_num_bins", "critic_symlog_low", "critic_symlog_high") if k in ac_cfg},
        )

    @property
    def device(self) -> torch.device:
        return next(self.actor.parameters()).device

    def update_target(self, ema_decay: float | None = None) -> None:
        decay = self.ema_decay if ema_decay is None else float(ema_decay)
        if decay < 0.0 or decay > 1.0:
            raise ValueError(f"ema_decay must be in [0, 1], got {decay}.")
        with torch.no_grad():
            for target_param, param in zip(self.target_critic.parameters(), self.critic.parameters()):
                target_param.data.lerp_(param.data, 1.0 - decay)

    def current_return_scale(self) -> torch.Tensor:
        return torch.clamp(self.return_ema_high - self.return_ema_low, min=self.return_scale_min)

    def update_return_scale(self, returns: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            p5 = _sorted_quantile(returns, 0.05).to(device=self.return_ema_low.device, dtype=self.return_ema_low.dtype)
            p95 = _sorted_quantile(returns, 0.95).to(
                device=self.return_ema_high.device, dtype=self.return_ema_high.dtype
            )
            if not bool(self.return_ema_initialized.item()):
                self.return_ema_low.copy_(p5)
                self.return_ema_high.copy_(p95)
                self.return_ema_initialized.fill_(True)
            else:
                decay = self.return_ema_decay
                self.return_ema_low.mul_(decay).add_(p5, alpha=1.0 - decay)
                self.return_ema_high.mul_(decay).add_(p95, alpha=1.0 - decay)
            return self.current_return_scale()

    def act(self, state_or_feat: RSSMState | torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        feat = state_or_feat.features() if isinstance(state_or_feat, RSSMState) else state_or_feat
        return self.actor.act(feat, deterministic=deterministic)

    def imagine_rollout(
        self,
        world_model: WorldModel,
        start_states: RSSMState,
        horizon: int | None = None,
        *,
        discount: float | None = None,
        lambda_: float | None = None,
        entropy_coef: float | None = None,
        imagine_sample: bool | None = None,
        update_scale: bool | None = None,
        explorer: LatentDisagreementEnsemble | None = None,
        intrinsic_weight: float = 0.0,
        extrinsic_weight: float = 1.0,
        update_explorer_stats: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Roll out policy in frozen world-model imagination and compute REINFORCE actor + critic losses.

        World model dynamics, reward head, and done head are executed strictly under torch.no_grad()
        on detached latent states so actor/critic gradients never leak into the RSSM.
        """
        if (isinstance(intrinsic_weight, bool) or not isinstance(intrinsic_weight, (int, float))
                or not math.isfinite(intrinsic_weight) or intrinsic_weight < 0.0):
            raise ValueError("intrinsic_weight must be finite and nonnegative.")
        if (isinstance(extrinsic_weight, bool) or not isinstance(extrinsic_weight, (int, float))
                or not math.isfinite(extrinsic_weight) or extrinsic_weight < 0.0):
            raise ValueError("extrinsic_weight must be finite and nonnegative.")
        rollout_horizon = self.horizon if horizon is None else int(horizon)
        if rollout_horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {rollout_horizon}.")
        gamma = self.discount if discount is None else float(discount)
        lam = self.lambda_ if lambda_ is None else float(lambda_)
        ent_coef = self.entropy_coef if entropy_coef is None else float(entropy_coef)
        sample_prior = self.imagine_sample if imagine_sample is None else bool(imagine_sample)
        should_update_scale = self.training if update_scale is None else bool(update_scale)
        should_update_explorer = should_update_scale if update_explorer_stats is None else bool(update_explorer_stats)

        state = start_states.detach()
        features_list: list[torch.Tensor] = []
        actions_list: list[torch.Tensor] = []
        log_probs_list: list[torch.Tensor] = []
        entropies_list: list[torch.Tensor] = []
        rewards_list: list[torch.Tensor] = []
        continues_list: list[torch.Tensor] = []

        for _ in range(rollout_horizon):
            feat_t = state.features().detach()
            dist = self.actor(feat_t)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()

            with torch.no_grad():
                next_state, _ = world_model.rssm.imagine(state, action.detach(), sample=sample_prior)
                next_feat = next_state.features()
                reward_t = world_model.reward_head(next_feat).squeeze(-1)
                done_logit_t = world_model.done_head(next_feat).squeeze(-1)
                continue_t = gamma * (1.0 - torch.sigmoid(done_logit_t))

            features_list.append(feat_t)
            actions_list.append(action.detach())
            log_probs_list.append(log_prob)
            entropies_list.append(entropy)
            rewards_list.append(reward_t.detach())
            continues_list.append(continue_t.detach())
            state = next_state.detach()

        features_list.append(state.features().detach())

        features = torch.stack(features_list, dim=0)  # [H+1, B, D]
        actions = torch.stack(actions_list, dim=0)  # [H, B]
        log_probs = torch.stack(log_probs_list, dim=0)  # [H, B]
        entropies = torch.stack(entropies_list, dim=0)  # [H, B]
        rewards = torch.stack(rewards_list, dim=0)  # [H, B]
        continues = torch.stack(continues_list, dim=0)  # [H, B]

        with torch.no_grad():
            target_values = self.target_critic(features)  # [H+1, B]
            alive_weights = compute_alive_weights(continues)  # [H, B]
            extrinsic_rewards = rewards  # Raw reward-head predictions, before weighting.
            rewards = float(extrinsic_weight) * extrinsic_rewards
            intrinsic_raw = torch.zeros_like(rewards)
            intrinsic_bonus = torch.zeros_like(rewards)
            if explorer is not None and intrinsic_weight > 0.0:
                intr = explorer.intrinsic_reward(
                    features[:-1].detach(), actions.detach(), update_stats=should_update_explorer,
                    weights=alive_weights.detach(),
                )
                intrinsic_raw = intr["raw"]
                intrinsic_bonus = float(intrinsic_weight) * intr["normalized"]
                rewards = rewards + intrinsic_bonus
            lambda_returns = compute_lambda_returns(rewards, target_values, continues, lambda_=lam)  # [H, B]
            if should_update_scale:
                return_scale = self.update_return_scale(lambda_returns)
            else:
                return_scale = self.current_return_scale()
            advantages = (lambda_returns - target_values[:-1]) / return_scale

        actor_pg_loss = -(alive_weights * log_probs * advantages.detach()).mean()
        weighted_entropy = (alive_weights * entropies).mean()
        actor_loss = actor_pg_loss - ent_coef * weighted_entropy

        if self.critic.critic_type == "mse":
            critic_values = self.critic(features[:-1].detach())  # [H, B]
            # Preserve historical rollout scaling and arithmetic bit for bit.
            critic_loss = 0.5 * (alive_weights * (critic_values - lambda_returns.detach()) ** 2).mean()
        else:
            critic_logits = self.critic.predict_logits(features[:-1].detach())
            critic_loss = self.critic.compute_loss_from_logits(critic_logits, lambda_returns.detach(), alive_weights)
            with torch.no_grad():
                critic_values = self.critic.decode_logits(critic_logits.detach(), out_dtype=features.dtype)

        return {
            "actor_loss": actor_loss,
            "actor_pg_loss": actor_pg_loss.detach(),
            "critic_loss": critic_loss,
            "entropy": entropies.mean().detach(),
            "weighted_entropy": weighted_entropy.detach(),
            "lambda_returns": lambda_returns.detach(),
            "target_values": target_values.detach(),
            "critic_values": critic_values.detach(),
            "advantages": advantages.detach(),
            "alive_weights": alive_weights.detach(),
            "rewards": rewards.detach(),
            "reward_mean": rewards.mean().detach(),
            "extrinsic_reward_mean": extrinsic_rewards.mean().detach(),
            "extrinsic_rewards": extrinsic_rewards.detach(),
            "intrinsic_raw": intrinsic_raw.detach(),
            "intrinsic_bonus": intrinsic_bonus.detach(),
            "continues": continues.detach(),
            "actions": actions.detach(),
            "log_probs": log_probs.detach(),
            "features": features.detach(),
            "return_scale": return_scale.detach(),
            "return_ema_low": self.return_ema_low.detach(),
            "return_ema_high": self.return_ema_high.detach(),
        }

    def compute_actor_critic_losses(
        self, world_model: WorldModel, start_states: RSSMState, *,
        extrinsic_weight: float = 1.0, **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute losses with the same frozen imagination contract as imagine_rollout."""
        return self.imagine_rollout(world_model, start_states,
                                    extrinsic_weight=extrinsic_weight, **kwargs)
