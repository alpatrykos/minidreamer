from __future__ import annotations

from dataclasses import dataclass, fields
import math

import torch
import torch.nn.functional as F
from minidreamer.models.norms import hidden_layers
from torch import nn


@dataclass
class RSSMState:
    deter: torch.Tensor
    stoch: torch.Tensor
    mean: torch.Tensor | None = None
    std: torch.Tensor | None = None
    logits: torch.Tensor | None = None

    def features(self) -> torch.Tensor:
        return torch.cat([self.deter, self.stoch], dim=-1)

    def map(self, fn) -> "RSSMState":
        return RSSMState(**{f.name: None if (v := getattr(self, f.name)) is None else fn(v)
                            for f in fields(self)})

    def detach(self) -> "RSSMState":
        return self.map(lambda v: v.detach())

    def to(self, *args, **kwargs) -> "RSSMState":
        return self.map(lambda v: v.to(*args, **kwargs))

    def __getitem__(self, index) -> "RSSMState":
        return self.map(lambda v: v[index])

    def repeat(self, count: int) -> "RSSMState":
        return self.map(lambda v: v.repeat(count, *([1] * (v.ndim - 1))))

    @classmethod
    def stack(cls, states, dim=0) -> "RSSMState":
        return cls(**{f.name: None if getattr(states[0], f.name) is None else
                      torch.stack([getattr(s, f.name) for s in states], dim=dim)
                      for f in fields(cls)})


def validate_ratio(value, name, upper=1.0, inclusive=True):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} must be a finite number")
    try:
        value = float(value)
    except ValueError:
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(value) or value < 0 or value > upper or (not inclusive and value == upper):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def validate_stochastic_config(stoch_type, stoch_categories, stoch_classes):
    if stoch_type not in ("gaussian", "categorical"):
        raise ValueError("Invalid stoch_type")
    for name, value, minimum in (("stoch_categories", stoch_categories, 1), ("stoch_classes", stoch_classes, 2)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {name}")


def stochastic_dim(config):
    validate_stochastic_config(config.get("stoch_type", "gaussian"),
                               config.get("stoch_categories", 32), config.get("stoch_classes", 32))
    if config.get("stoch_type", "gaussian") == "categorical":
        return config.get("stoch_categories", 32) * config.get("stoch_classes", 32)
    return int(config["stoch_dim"])


class RSSM(nn.Module):
    def __init__(
        self,
        action_dim: int,
        embedding_dim: int = 256,
        deter_dim: int = 256,
        stoch_dim: int = 32,
        hidden_dim: int = 256,
        min_std: float = 0.1,
        stoch_type: str = "gaussian",
        stoch_categories: int = 32,
        stoch_classes: int = 32,
        unimix_ratio: float = 0.01,
        mlp_norm: str = "none",
        mlp_activation: str = "elu",
    ) -> None:
        super().__init__()
        validate_stochastic_config(stoch_type, stoch_categories, stoch_classes)
        self.stoch_type = stoch_type
        self.stoch_categories = stoch_categories
        self.stoch_classes = stoch_classes
        self.unimix_ratio = validate_ratio(unimix_ratio, "unimix_ratio", inclusive=False)
        if stoch_type == "categorical":
            stoch_dim = stoch_categories * stoch_classes
        self.feature_dim = deter_dim + stoch_dim
        self.action_dim = action_dim
        self.embedding_dim = embedding_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.hidden_dim = hidden_dim
        self.min_std = min_std

        self.input_net = nn.Sequential(
            *hidden_layers(stoch_dim + action_dim, hidden_dim, mlp_norm, mlp_activation),
        )
        self.gru = nn.GRUCell(hidden_dim, deter_dim)
        self.prior_net = nn.Sequential(
            *hidden_layers(deter_dim, hidden_dim, mlp_norm, mlp_activation),
            nn.Linear(hidden_dim, 2 * stoch_dim if stoch_type == "gaussian" else stoch_dim),
        )
        self.posterior_net = nn.Sequential(
            *hidden_layers(deter_dim + embedding_dim, hidden_dim, mlp_norm, mlp_activation),
            nn.Linear(hidden_dim, 2 * stoch_dim if stoch_type == "gaussian" else stoch_dim),
        )

    def initial(self, batch_size: int, device: torch.device) -> RSSMState:
        zeros_deter = torch.zeros(batch_size, self.deter_dim, device=device)
        zeros_stoch = torch.zeros(batch_size, self.stoch_dim, device=device)
        if self.stoch_type == "categorical":
            return RSSMState(zeros_deter, zeros_stoch, logits=torch.zeros(
                batch_size, self.stoch_categories, self.stoch_classes, device=device))
        return RSSMState(
            deter=zeros_deter,
            stoch=zeros_stoch,
            mean=zeros_stoch,
            std=torch.ones_like(zeros_stoch),
        )

    initial_state = initial

    def categorical_probs(self, logits):
        probs = logits.float().softmax(dim=-1)
        if self.unimix_ratio > 0:
            probs = (1 - self.unimix_ratio) * probs + self.unimix_ratio / self.stoch_classes
        return probs

    def sample_categorical(self, logits, sample=True):
        probs = self.categorical_probs(logits)
        idx = torch.distributions.Categorical(probs=probs).sample() if sample else probs.argmax(-1)
        one_hot = F.one_hot(idx, self.stoch_classes).to(probs.dtype)
        # Parentheses make the forward correction exactly zero in floating point.
        stoch = one_hot + (probs - probs.detach()) if sample else one_hot
        return stoch.to(logits.dtype).flatten(-2)

    @staticmethod
    def kl_categorical(q_probs, p_probs):
        q, p = q_probs.float(), p_probs.float()
        # A normal-sized floor also bounds the reciprocal in log's backward;
        # float32.tiny can overflow for scaled losses just above that floor.
        floor = 1e-12
        return (q * (q.clamp_min(floor).log() - p.clamp_min(floor).log())).sum((-1, -2)).clamp_min(0)

    def _stats(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw_std = torch.chunk(tensor, 2, dim=-1)
        std = F.softplus(raw_std) + self.min_std
        return mean, std

    def _action_one_hot(self, action: torch.Tensor) -> torch.Tensor:
        action = action.long().view(-1)
        return F.one_hot(action, num_classes=self.action_dim).float()

    def _next_deter(self, prev_state: RSSMState, action: torch.Tensor) -> torch.Tensor:
        action_one_hot = self._action_one_hot(action)
        gru_input = self.input_net(torch.cat([prev_state.stoch, action_one_hot], dim=-1))
        return self.gru(gru_input, prev_state.deter)

    def prior(self, deter: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.stoch_type == "categorical":
            return self.prior_net(deter).reshape(*deter.shape[:-1], self.stoch_categories, self.stoch_classes), None
        return self._stats(self.prior_net(deter))

    def posterior(self, deter: torch.Tensor, embed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.stoch_type == "categorical":
            logits = self.posterior_net(torch.cat([deter, embed], dim=-1))
            return logits.reshape(*deter.shape[:-1], self.stoch_categories, self.stoch_classes), None
        return self._stats(self.posterior_net(torch.cat([deter, embed], dim=-1)))

    @staticmethod
    def sample(mean: torch.Tensor, std: torch.Tensor, sample: bool = True) -> torch.Tensor:
        if sample:
            return mean + torch.randn_like(std) * std
        return mean

    def observe(
        self,
        prev_state: RSSMState,
        prev_action: torch.Tensor | None,
        embed: torch.Tensor,
        sample: bool = True,
    ) -> tuple[RSSMState, tuple[torch.Tensor, torch.Tensor | None]]:
        if prev_action is None:
            deter = prev_state.deter
        else:
            deter = self._next_deter(prev_state, prev_action)
        if self.stoch_type == "categorical":
            prior_logits, _ = self.prior(deter)
            logits, _ = self.posterior(deter, embed)
            return RSSMState(deter, self.sample_categorical(logits, sample), logits=logits), (prior_logits, None)
        prior_mean, prior_std = self.prior(deter)
        post_mean, post_std = self.posterior(deter, embed)
        stoch = self.sample(post_mean, post_std, sample=sample)
        state = RSSMState(deter=deter, stoch=stoch, mean=post_mean, std=post_std)
        return state, (prior_mean, prior_std)

    def imagine(
        self,
        prev_state: RSSMState,
        action: torch.Tensor,
        sample: bool = False,
    ) -> tuple[RSSMState, tuple[torch.Tensor, torch.Tensor | None]]:
        deter = self._next_deter(prev_state, action)
        if self.stoch_type == "categorical":
            logits, _ = self.prior(deter)
            return RSSMState(deter, self.sample_categorical(logits, sample), logits=logits), (logits, None)
        mean, std = self.prior(deter)
        stoch = self.sample(mean, std, sample=sample)
        state = RSSMState(deter=deter, stoch=stoch, mean=mean, std=std)
        return state, (mean, std)

    @staticmethod
    def kl_divergence_per_dim(
        post_mean: torch.Tensor,
        post_std: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_std: torch.Tensor,
    ) -> torch.Tensor:
        log_var_ratio = 2.0 * (torch.log(prior_std) - torch.log(post_std))
        var_ratio = (post_std / prior_std) ** 2
        mean_term = ((post_mean - prior_mean) / prior_std) ** 2
        return 0.5 * (var_ratio + mean_term + log_var_ratio - 1.0)

    @staticmethod
    def kl_divergence(
        post_mean: torch.Tensor,
        post_std: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_std: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sum(
            RSSM.kl_divergence_per_dim(post_mean, post_std, prior_mean, prior_std),
            dim=-1,
        )

