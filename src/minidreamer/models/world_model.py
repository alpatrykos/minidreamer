from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from minidreamer.models.decoder import ConvDecoder
from minidreamer.models.encoder import ConvEncoder
from minidreamer.models.heads import DoneHead, RewardHead
from minidreamer.models.rssm import RSSM, RSSMState, validate_ratio
from minidreamer.utils.common import masked_mean


@dataclass
class WorldModelOutputs:
    states: list[RSSMState]
    prior_mean: torch.Tensor | None
    prior_std: torch.Tensor | None
    post_mean: torch.Tensor | None
    post_std: torch.Tensor | None
    reward_pred: torch.Tensor
    done_logits: torch.Tensor
    reconstructions: torch.Tensor | None
    embeddings: torch.Tensor | None = None
    prior_logits: torch.Tensor | None = None
    post_logits: torch.Tensor | None = None


class WorldModel(nn.Module):
    def __init__(
        self,
        action_dim: int,
        embedding_dim: int = 256,
        deter_dim: int = 256,
        stoch_dim: int = 32,
        hidden_dim: int = 256,
        use_decoder: bool = True,
        min_std: float = 0.1,
        obs_channels: int = 3,
        stoch_type: str = "gaussian",
        stoch_categories: int = 32,
        stoch_classes: int = 32,
        unimix_ratio: float = 0.01,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.embedding_dim = embedding_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.hidden_dim = hidden_dim
        self.use_decoder = use_decoder
        self.obs_channels = obs_channels

        self.encoder = ConvEncoder(in_channels=obs_channels, embedding_dim=embedding_dim)
        self.rssm = RSSM(
            action_dim=action_dim,
            embedding_dim=embedding_dim,
            deter_dim=deter_dim,
            stoch_dim=stoch_dim,
            hidden_dim=hidden_dim,
            min_std=min_std,
            stoch_type=stoch_type, stoch_categories=stoch_categories,
            stoch_classes=stoch_classes, unimix_ratio=unimix_ratio,
        )
        self.stoch_dim = self.rssm.stoch_dim
        self.feature_dim = feature_dim = self.rssm.feature_dim
        self.reward_head = RewardHead(feature_dim, hidden_dim=hidden_dim)
        self.done_head = DoneHead(feature_dim, hidden_dim=hidden_dim)
        self.decoder = ConvDecoder(feature_dim, out_channels=obs_channels) if use_decoder else None

    @classmethod
    def from_config(cls, config: dict, action_dim: int, obs_channels: int = 3) -> "WorldModel":
        model_cfg = config["model"]
        if config.get("training", {}).get("kl_balance") is not None:
            validate_ratio(config["training"]["kl_balance"], "kl_balance")
        return cls(
            action_dim=action_dim,
            embedding_dim=model_cfg["embedding_dim"],
            deter_dim=model_cfg["deter_dim"],
            stoch_dim=model_cfg["stoch_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            use_decoder=model_cfg.get("use_decoder", True),
            min_std=model_cfg.get("min_std", 0.1),
            obs_channels=obs_channels,
            **{k: model_cfg[k] for k in ("stoch_type", "stoch_categories", "stoch_classes", "unimix_ratio") if k in model_cfg},
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def initial_state(self, batch_size: int) -> RSSMState:
        return self.rssm.initial(batch_size=batch_size, device=self.device)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() < 4:
            raise ValueError(f"Expected at least 4 dims for observations, got {obs.shape}.")
        leading_shape = obs.shape[:-3]
        flat_obs = obs.reshape(-1, *obs.shape[-3:])
        flat_embeddings = self.encoder(flat_obs)
        return flat_embeddings.reshape(*leading_shape, -1)

    def observe_sequence(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        sample: bool = True,
        decode: bool = True,
    ) -> WorldModelOutputs:
        if obs.dim() != 5:
            raise ValueError(f"Expected obs shape [B, T+1, C, H, W], got {obs.shape}.")
        if actions.dim() != 2:
            raise ValueError(f"Expected actions shape [B, T], got {actions.shape}.")
        batch_size, time_steps = actions.shape
        embeddings = self.encode(obs)
        state, _ = self.rssm.observe(self.initial_state(batch_size), None, embeddings[:, 0], sample=sample)

        states = [state]
        prior_means = []
        prior_stds = []
        post_means = []
        post_stds = []
        features_list = []

        for t in range(time_steps):
            next_state, (prior_mean, prior_std) = self.rssm.observe(
                state,
                actions[:, t],
                embeddings[:, t + 1],
                sample=sample,
            )
            prior_means.append(prior_mean)
            prior_stds.append(prior_std)
            post_means.append(next_state.mean)
            post_stds.append(next_state.std)
            features_list.append(next_state.features())
            states.append(next_state)
            state = next_state

        features = torch.stack(features_list, dim=1)
        flat_features = features.reshape(batch_size * time_steps, -1)
        reward_pred = self.reward_head(flat_features).reshape(batch_size, time_steps)
        done_logits = self.done_head(flat_features).reshape(batch_size, time_steps)
        if decode and self.decoder is not None:
            flat_recon = self.decoder(flat_features)
            recon_tensor = flat_recon.reshape(batch_size, time_steps, *flat_recon.shape[1:])
        else:
            recon_tensor = None
        return WorldModelOutputs(
            states=states,
            prior_mean=torch.stack(prior_means, dim=1) if self.rssm.stoch_type == "gaussian" else None,
            prior_logits=torch.stack(prior_means, dim=1) if self.rssm.stoch_type == "categorical" else None,
            post_logits=torch.stack([s.logits for s in states[1:]], dim=1) if self.rssm.stoch_type == "categorical" else None,
            prior_std=torch.stack(prior_stds, dim=1) if self.rssm.stoch_type == "gaussian" else None,
            post_mean=torch.stack(post_means, dim=1) if self.rssm.stoch_type == "gaussian" else None,
            post_std=torch.stack(post_stds, dim=1) if self.rssm.stoch_type == "gaussian" else None,
            reward_pred=reward_pred,
            done_logits=done_logits,
            reconstructions=recon_tensor,
            embeddings=embeddings,
        )

    def compute_losses_from_outputs(
        self,
        outputs: WorldModelOutputs,
        batch: dict[str, torch.Tensor],
        config: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        training_cfg = config["training"]
        rewards = batch["rewards"]
        mask = batch["mask"]
        if bool(training_cfg.get("binary_reward_target", False)):
            reward_target = (rewards > 0.0).to(rewards.dtype)
        else:
            reward_target = rewards

        reward_sq_err = F.mse_loss(outputs.reward_pred, reward_target, reduction="none")
        reward_pos_weight = float(training_cfg.get("reward_pos_weight", 1.0))
        if reward_pos_weight != 1.0:
            reward_weights = torch.where(
                reward_target > 0.0,
                torch.full_like(reward_target, reward_pos_weight),
                torch.ones_like(reward_target),
            )
            reward_loss = masked_mean(reward_sq_err * reward_weights, mask)
        else:
            reward_loss = masked_mean(reward_sq_err, mask)

        done_target_name = str(training_cfg.get("done_target", "done"))
        if done_target_name == "done":
            done_target = batch["done"]
        elif done_target_name == "terminated":
            if "terminated" not in batch:
                raise KeyError("Batch must include 'terminated' when training.done_target == 'terminated'.")
            done_target = batch["terminated"]
        else:
            raise ValueError(f"Unsupported training.done_target: {done_target_name!r}")

        done_pos_weight = float(training_cfg.get("done_pos_weight", 1.0))
        if done_pos_weight != 1.0:
            pos_weight_tensor = torch.tensor(
                done_pos_weight,
                dtype=outputs.done_logits.dtype,
                device=outputs.done_logits.device,
            )
            done_bce_weighted = F.binary_cross_entropy_with_logits(
                outputs.done_logits,
                done_target,
                pos_weight=pos_weight_tensor,
                reduction="none",
            )
            done_loss = masked_mean(done_bce_weighted, mask)
        else:
            done_loss = masked_mean(
                F.binary_cross_entropy_with_logits(outputs.done_logits, done_target, reduction="none"),
                mask,
            )

        balance = training_cfg.get("kl_balance")
        if balance is not None:
            balance = validate_ratio(balance, "kl_balance")
        # A posterior sample also feeds later recurrent priors. Detach that
        # input on the dynamics branch so its KL cannot train the encoder or
        # posterior indirectly through earlier timesteps. Values stay identical.
        dyn_stats = None
        if balance is not None and "actions" in batch:
            deter = outputs.states[0].deter.detach()
            stats = []
            for t, previous in enumerate(outputs.states[:-1]):
                deter = self.rssm._next_deter(
                    RSSMState(deter, previous.stoch.detach()), batch["actions"][:, t])
                stats.append(self.rssm.prior_net(deter))
            dyn_stats = torch.stack(stats, dim=1)
        if self.rssm.stoch_type == "categorical":
            q = self.rssm.categorical_probs(outputs.post_logits)
            p = self.rssm.categorical_probs(outputs.prior_logits)
            kl_per_step = self.rssm.kl_categorical(q, p)
            dyn_p = p if dyn_stats is None else self.rssm.categorical_probs(dyn_stats.reshape_as(outputs.prior_logits))
            dyn_raw = self.rssm.kl_categorical(q.detach(), dyn_p)
            rep_raw = self.rssm.kl_categorical(q, p.detach())
            entropy = -(q * q.clamp_min(torch.finfo(q.dtype).tiny).log()).sum((-1, -2))
        else:
            q, qs, p, ps = outputs.post_mean, outputs.post_std, outputs.prior_mean, outputs.prior_std
            kl_per_step = self.rssm.kl_divergence(q, qs, p, ps)
            dyn_p, dyn_ps = (p, ps) if dyn_stats is None else self.rssm._stats(dyn_stats)
            dyn_raw = self.rssm.kl_divergence(q.detach(), qs.detach(), dyn_p, dyn_ps)
            rep_raw = self.rssm.kl_divergence(q, qs, p.detach(), ps.detach())
            entropy = (qs.log() + 0.5 * (1.0 + np.log(2.0 * np.pi))).sum(-1)
        free_nats = torch.full_like(kl_per_step, float(training_cfg.get("free_nats", 1.0)))
        raw_kl = masked_mean(kl_per_step, mask)
        dyn = torch.maximum(dyn_raw, free_nats)
        rep = torch.maximum(rep_raw, free_nats)
        kl_loss = masked_mean(torch.maximum(kl_per_step, free_nats) if balance is None
                              else balance * dyn + (1 - balance) * rep, mask)

        if outputs.reconstructions is not None and training_cfg.get("beta_recon", 0.0) > 0.0:
            recon_target = batch["obs"][:, 1:]
            pixel_sq_err = F.mse_loss(outputs.reconstructions, recon_target, reduction="none")
            recon_chroma_weight = float(training_cfg.get("recon_chroma_weight", 0.0))
            if recon_chroma_weight > 0.0:
                chroma = (
                    recon_target.max(dim=-3, keepdim=True).values
                    - recon_target.min(dim=-3, keepdim=True).values
                )
                pixel_weights = 1.0 + recon_chroma_weight * chroma
                recon_error = (pixel_sq_err * pixel_weights).mean(dim=(2, 3, 4))
            else:
                recon_error = pixel_sq_err.mean(dim=(2, 3, 4))
            recon_loss = masked_mean(recon_error, mask)
        else:
            recon_loss = torch.zeros((), device=self.device)

        total_loss = (
            float(training_cfg.get("beta_reward", 1.0)) * reward_loss
            + float(training_cfg.get("beta_done", 1.0)) * done_loss
            + float(training_cfg.get("beta_kl", 1.0)) * kl_loss
            + float(training_cfg.get("beta_recon", 0.0)) * recon_loss
        )
        return {
            "loss": total_loss,
            "reward_loss": reward_loss.detach(),
            "done_loss": done_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "raw_kl": raw_kl.detach(),
            "kl_raw": raw_kl.detach(),
            "kl_dyn": masked_mean(dyn, mask),
            "kl_rep": masked_mean(rep, mask),
            "post_entropy": masked_mean(entropy, mask).detach(),
            "recon_loss": recon_loss.detach(),
            "reward_mse": reward_sq_err.mul(mask).sum() / mask.sum().clamp_min(1.0),
            "done_bce": F.binary_cross_entropy_with_logits(outputs.done_logits, done_target, reduction="none").mul(mask).sum() / mask.sum().clamp_min(1.0),
        }

    def compute_losses(self, batch: dict[str, torch.Tensor], config: dict[str, Any]) -> dict[str, torch.Tensor]:
        outputs = self.observe_sequence(batch["obs"], batch["actions"], sample=True)
        return self.compute_losses_from_outputs(outputs, batch, config)

    def posterior_step(
        self,
        prev_state: RSSMState,
        prev_action: int | torch.Tensor | None,
        observation: np.ndarray | torch.Tensor,
        sample: bool = False,
    ) -> RSSMState:
        obs_tensor = self._prepare_single_observation(observation)
        embed = self.encode(obs_tensor)
        if prev_action is None:
            action_tensor = None
        else:
            action_tensor = torch.as_tensor(prev_action, device=self.device).view(1)
        state, _ = self.rssm.observe(prev_state, action_tensor, embed, sample=sample)
        return state

    def imagine_rollout(
        self,
        start_state: RSSMState,
        action_sequences: torch.Tensor,
        sample: bool = False,
    ) -> dict[str, torch.Tensor]:
        if action_sequences.dim() == 1:
            action_sequences = action_sequences.unsqueeze(0)
        batch_size, horizon = action_sequences.shape
        state = start_state if start_state.deter.shape[0] == batch_size else start_state.repeat(batch_size)
        rewards = []
        done_logits = []
        states = []
        for t in range(horizon):
            state, _ = self.rssm.imagine(state, action_sequences[:, t], sample=sample)
            features = state.features()
            rewards.append(self.reward_head(features).squeeze(-1))
            done_logits.append(self.done_head(features).squeeze(-1))
            states.append(state)
        return {
            "states": states,
            "reward_pred": torch.stack(rewards, dim=1),
            "done_logits": torch.stack(done_logits, dim=1),
        }

    def score_action_sequences(
        self,
        start_state: RSSMState,
        action_sequences: torch.Tensor,
        discount: float = 0.99,
        use_done_mask: bool = True,
    ) -> dict[str, torch.Tensor]:
        rollout = self.imagine_rollout(start_state, action_sequences, sample=False)
        reward_pred = rollout["reward_pred"]
        done_prob = torch.sigmoid(rollout["done_logits"])
        alive = torch.ones(reward_pred.shape[0], device=self.device)
        scores = torch.zeros_like(alive)
        for t in range(reward_pred.shape[1]):
            scores = scores + (discount**t) * alive * reward_pred[:, t]
            if use_done_mask:
                alive = alive * (1.0 - done_prob[:, t])
        rollout["scores"] = scores
        rollout["done_prob"] = done_prob
        return rollout

    def _prepare_single_observation(self, observation: np.ndarray | torch.Tensor) -> torch.Tensor:
        if torch.is_tensor(observation):
            obs_tensor = observation.to(self.device).float()
        else:
            obs_tensor = torch.as_tensor(observation, device=self.device).float()
        if obs_tensor.dim() == 3 and obs_tensor.shape[-1] in (1, 3):
            obs_tensor = obs_tensor.permute(2, 0, 1).unsqueeze(0)
        elif obs_tensor.dim() == 3 and obs_tensor.shape[0] in (1, 3):
            obs_tensor = obs_tensor.unsqueeze(0)
        elif obs_tensor.dim() == 4:
            pass
        else:
            raise ValueError(f"Unsupported observation shape {tuple(obs_tensor.shape)}.")
        return obs_tensor

