from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from minidreamer.models.rssm import stochastic_dim
from torch.nn import functional as F

from minidreamer.models.actor_critic import _build_mlp
from minidreamer.utils.common import masked_mean


class LatentDisagreementEnsemble(nn.Module):
    """Predict next encoder embeddings without training the representation itself."""

    def __init__(
        self, feature_dim: int, action_dim: int, embedding_dim: int,
        ensemble_size: int = 5, hidden_dim: int = 256, num_layers: int = 2,
        ema_decay: float = 0.99, std_min: float = 1e-4, clip_max: float = 3.0,
        mlp_norm: str = "none", mlp_activation: str = "elu",
    ) -> None:
        super().__init__()
        for name, value, minimum in (
            ("feature_dim", feature_dim, 1), ("action_dim", action_dim, 1),
            ("embedding_dim", embedding_dim, 1), ("ensemble_size", ensemble_size, 2),
            ("hidden_dim", hidden_dim, 1), ("num_layers", num_layers, 1),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        for name, value in (("ema_decay", ema_decay), ("std_min", std_min), ("clip_max", clip_max)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number.")
        if not 0 <= ema_decay <= 1:
            raise ValueError("ema_decay must be in [0, 1].")
        if not math.isfinite(std_min) or std_min <= 0:
            raise ValueError("std_min must be finite and positive.")
        if not math.isfinite(clip_max) or clip_max <= 0:
            raise ValueError("clip_max must be finite and positive.")
        self.action_dim = action_dim
        self.ema_decay = float(ema_decay)
        self.std_min = float(std_min)
        self.clip_max = float(clip_max)
        self.heads = nn.ModuleList([
            _build_mlp(feature_dim + action_dim, embedding_dim, hidden_dim, num_layers, mlp_norm, mlp_activation)
            for _ in range(ensemble_size)
        ])
        self.register_buffer("disag_ema_mean", torch.tensor(0.0))
        self.register_buffer("disag_ema_var", torch.tensor(1.0))
        self.register_buffer("disag_ema_initialized", torch.tensor(False))

    @classmethod
    def from_config(
        cls, config: dict[str, Any], action_dim: int,
        feature_dim: int | None = None, embedding_dim: int | None = None,
    ) -> LatentDisagreementEnsemble:
        model = config["model"]
        cfg = config.get("exploration") or {}
        kwargs = {}
        for key, cast in (
            ("ensemble_size", int), ("hidden_dim", int), ("num_layers", int),
            ("ema_decay", float), ("std_min", float), ("clip_max", float),
        ):
            if key in cfg:
                if isinstance(cfg[key], bool):
                    raise ValueError(f"{key} must not be a bool.")
                kwargs[key] = cast(cfg[key])
        return cls(
            feature_dim if feature_dim is not None else int(model["deter_dim"]) + stochastic_dim(model),
            action_dim,
            embedding_dim if embedding_dim is not None else int(model["embedding_dim"]),
            mlp_norm=cfg.get("mlp_norm", "none"), mlp_activation=cfg.get("mlp_activation", "elu"),
            **kwargs,
        )

    def forward(self, feat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        action_oh = F.one_hot(actions.long(), num_classes=self.action_dim).to(feat.dtype)
        inputs = torch.cat([feat, action_oh], dim=-1)
        return torch.stack([head(inputs) for head in self.heads], dim=0)

    def compute_loss(
        self, features: torch.Tensor, actions: torch.Tensor,
        target_embeddings: torch.Tensor, mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        preds = self(features.detach(), actions.detach())
        errors = (preds - target_embeddings.detach().unsqueeze(0)).square().mean(dim=-1)
        loss = torch.stack([masked_mean(error, mask.detach()) for error in errors]).mean()
        raw = preds.detach().var(dim=0, unbiased=False).mean(dim=-1)
        return {"loss": loss, "raw_disagreement": masked_mean(raw, mask.detach()).detach()}

    @torch.no_grad()
    def raw_disagreement(self, feat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self(feat.detach(), actions.detach()).var(dim=0, unbiased=False).mean(dim=-1)

    @torch.no_grad()
    def intrinsic_reward(
        self, feat: torch.Tensor, actions: torch.Tensor, *, update_stats: bool = False,
        weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        raw = self.raw_disagreement(feat.detach(), actions.detach())
        w = None
        if weights is not None:
            w = weights.detach().to(dtype=raw.dtype, device=raw.device)
            if w.shape != raw.shape:
                raise ValueError("weights must have the same shape as raw disagreement.")
            w = w.clamp_min(0.0)
            total_w = w.sum()
        has_samples = raw.numel() > 0 and (w is None or total_w > 0)
        if update_stats and has_samples:
            if w is None:
                mean, var = raw.mean(), raw.var(unbiased=False)
            else:
                mean = (w * raw).sum() / total_w
                var = ((w * (raw - mean).square()).sum() / total_w).clamp_min(0.0)
            if not bool(self.disag_ema_initialized.item()):
                self.disag_ema_mean.copy_(mean)
                self.disag_ema_var.copy_(var)
                self.disag_ema_initialized.fill_(True)
            else:
                # Total mixture variance includes the shift between batch means.
                alpha = 1.0 - self.ema_decay
                delta = mean - self.disag_ema_mean
                self.disag_ema_mean.add_(delta, alpha=alpha)
                self.disag_ema_var.lerp_(var, alpha).add_(delta.square(), alpha=alpha * self.ema_decay)
                self.disag_ema_var.clamp_min_(0.0)
        std = self.disag_ema_var.clamp_min(0.0).sqrt().clamp_min(self.std_min)
        normalized = ((raw - self.disag_ema_mean) / std).clamp(0.0, self.clip_max)
        if w is not None and not has_samples and not bool(self.disag_ema_initialized.item()):
            normalized = torch.zeros_like(raw)
        return {"raw": raw, "normalized": normalized,
                "ema_mean": self.disag_ema_mean.detach().clone(), "ema_std": std.detach()}
