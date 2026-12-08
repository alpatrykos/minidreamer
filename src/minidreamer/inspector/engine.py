from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from minidreamer.diagnostics import _paint_green_goal_gray
from minidreamer.envs.make_env import action_names_from_config, make_env, validate_env_id
from minidreamer.models.actor_critic import DreamerActorCritic, ValueCritic
from minidreamer.models.norms import symexp
from minidreamer.models.rssm import RSSMState, stochastic_dim
from minidreamer.models.world_model import WorldModel
from minidreamer.serialization import (
    load_checkpoint_payload,
    load_dreamer_explorer_actor_critic_from_payload,
    load_dreamer_explorer_from_payload,
)
from minidreamer.utils.common import get_device

STANDARD_MINIGRID_ACTIONS: tuple[str, ...] = (
    "left",
    "right",
    "forward",
    "pickup",
    "drop",
    "toggle",
    "done",
)

GREEN_EXCESS_THRESHOLD = 0.25
GREEN_MIN_PIXELS = 20

MASK_TARGETS = ("none", "green", "yellow", "red", "blue", "all_chroma")


def validate_mask(target: str) -> str:
    if not isinstance(target, str) or target not in MASK_TARGETS:
        raise ValueError(f"Invalid mask_target {target!r}; expected {MASK_TARGETS}")
    return target


def mask_observation(obs: np.ndarray, target: str) -> tuple[np.ndarray, int]:
    """Colour intervention on normalized ego RGB; preserve the legacy green edit."""
    validate_mask(target)
    if target == "green":
        # Retain the historical 0.25 threshold and G := R edit exactly, including
        # antialiased edge pixels, for existing FourRooms counterfactual evidence.
        return _paint_green_goal_gray(obs, excess_threshold=GREEN_EXCESS_THRESHOLD)
    out = obs.copy()
    r, g, b = obs[..., 0], obs[..., 1], obs[..., 2]
    if target == "none":
        return out, 0
    if target == "all_chroma":
        out[:] = obs.mean(axis=-1, keepdims=True)
        return out, int(np.count_nonzero(np.any(out != obs, axis=-1)))
    if target == "yellow":
        selected = (r > .45) & (g > .45) & (b < .35) & (np.minimum(r, g) - b > .2)
    elif target == "red":
        selected = (r > .45) & (r - b > .25)
        # MiniGrid's ego agent occupies the bottom central cell of its 7x7 view.
        height, width = selected.shape
        selected[height * 6 // 7:, width * 3 // 7:(width * 4 + 6) // 7] = False
    else:
        selected = (b > .45) & (b - r > .15)
    gray = b if target in ("yellow", "red") else obs.mean(axis=-1)
    out[selected] = gray[selected, None]
    return out, int(selected.sum())


def encode_rgb_png_base64(
    image: np.ndarray,
    *,
    quantize_colors: int | None = None,
) -> str:
    """Encode an HxWx3 RGB array (float [0, 1] or uint8 [0, 255]) as base64 PNG."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.floating):
        arr_u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    else:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr_u8, mode="RGB")
    if quantize_colors is not None and quantize_colors > 0:
        pil_img = pil_img.quantize(
            colors=int(quantize_colors),
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _infer_action_dim_from_payload(payload: dict[str, Any]) -> int:
    model_state = payload.get("model_state")
    config = payload.get("config", {})
    if isinstance(model_state, dict) and "rssm.input_net.0.weight" in model_state:
        stoch_dim = stochastic_dim(config["model"])
        input_weight = model_state["rssm.input_net.0.weight"]
        action_dim = int(input_weight.shape[1] - stoch_dim)
        if action_dim > 0:
            return action_dim
    ac_state = payload.get("actor_critic_state")
    if isinstance(ac_state, dict):
        actor_weights = [
            (k, v)
            for k, v in ac_state.items()
            if k.startswith("actor.net.") and k.endswith(".weight") and v.ndim == 2
        ]
        if actor_weights:
            actor_weights.sort(key=lambda item: int(item[0].split(".")[2]))
            return int(actor_weights[-1][1].shape[0])
    raise ValueError("Unable to infer action_dim from checkpoint payload.")


def _resolve_action_names(config: dict[str, Any], action_dim: int) -> list[str]:
    env_cfg = config.get("env") or {}
    try:
        configured = action_names_from_config(env_cfg)
    except ValueError:
        configured = None
    if configured is not None and len(configured) == action_dim:
        return list(configured)
    if action_dim <= len(STANDARD_MINIGRID_ACTIONS):
        return list(STANDARD_MINIGRID_ACTIONS[:action_dim])
    return [f"action_{i}" for i in range(action_dim)]


def _check_goal_pixels(
    obs_hwc: np.ndarray,
    excess_threshold: float = GREEN_EXCESS_THRESHOLD,
    min_pixels: int = GREEN_MIN_PIXELS,
) -> dict[str, Any]:
    green_excess = obs_hwc[:, :, 1] - np.maximum(obs_hwc[:, :, 0], obs_hwc[:, :, 2])
    mask = green_excess > excess_threshold
    pixel_count = int(mask.sum())
    max_excess = float(green_excess.max()) if green_excess.size > 0 else 0.0
    mean_excess = float(green_excess[mask].mean()) if pixel_count > 0 else 0.0
    return {
        "goal_visible": pixel_count >= min_pixels,
        "green_pixel_count": pixel_count,
        "max_green_excess": round(max_excess, 4),
        "mean_true_green_excess": round(mean_excess, 4),
    }


def _summarize_recon_green(
    obs_hwc: np.ndarray,
    recon_hwc: np.ndarray | None,
    excess_threshold: float = GREEN_EXCESS_THRESHOLD,
    min_pixels: int = GREEN_MIN_PIXELS,
) -> dict[str, Any]:
    base = _check_goal_pixels(obs_hwc, excess_threshold=excess_threshold, min_pixels=min_pixels)
    if recon_hwc is None:
        return {
            **base,
            "recon_mse": None,
            "mean_recon_green_excess": None,
            "decoded_to_true_ratio": None,
        }
    recon_mse = float(np.mean((recon_hwc - obs_hwc) ** 2))
    true_excess = obs_hwc[:, :, 1] - np.maximum(obs_hwc[:, :, 0], obs_hwc[:, :, 2])
    recon_excess = recon_hwc[:, :, 1] - np.maximum(recon_hwc[:, :, 0], recon_hwc[:, :, 2])
    mask = true_excess > excess_threshold
    pixel_count = int(mask.sum())
    if pixel_count > 0:
        mean_true = float(true_excess[mask].mean())
        mean_recon = float(recon_excess[mask].mean())
        ratio = float(mean_recon / mean_true) if mean_true > 0.0 else None
    else:
        mean_recon = None
        ratio = None
    return {
        **base,
        "recon_mse": round(recon_mse, 6),
        "mean_recon_green_excess": round(mean_recon, 4) if mean_recon is not None else None,
        "decoded_to_true_ratio": round(ratio, 4) if ratio is not None else None,
    }


def _extract_critic_dist(
    critic: ValueCritic,
    feat: torch.Tensor,
    *,
    include_bin_arrays: bool = True,
) -> tuple[float, dict[str, Any]]:
    if critic.critic_type == "twohot":
        logits = critic.predict_logits(feat)
        probs_t = torch.softmax(logits.float(), dim=-1).squeeze(0)
        val_t = critic.decode_logits(logits, out_dtype=torch.float32).squeeze(0)
        value = float(val_t.item())
        probs_np = probs_t.detach().cpu().numpy()
        bins_symlog_np = critic.bins.detach().cpu().numpy()
        bins_real_np = symexp(critic.bins, max_abs=critic.max_abs).detach().cpu().numpy()

        tiny = float(np.finfo(np.float32).tiny)
        entropy = float(-np.sum(probs_np * np.log(np.clip(probs_np, tiny, 1.0))))

        # Zoom window covering both [-1.0, +2.0] symlog and any bin with meaningful mass.
        num_bins = int(bins_symlog_np.shape[0])
        active_indices = np.where((probs_np > 1e-3) | ((bins_symlog_np >= -0.8) & (bins_symlog_np <= 1.8)))[0]
        if active_indices.size > 0:
            lo = max(0, int(active_indices[0]) - 2)
            hi = min(num_bins - 1, int(active_indices[-1]) + 2)
        else:
            lo, hi = 0, num_bins - 1

        dist_info: dict[str, Any] = {
            "type": "twohot",
            "value": round(value, 5),
            "num_bins": num_bins,
            "entropy": round(entropy, 4),
            "zoom_window": [lo, hi],
            "probs": [round(float(p), 5) for p in probs_np],
        }
        if include_bin_arrays:
            dist_info["bins_symlog"] = [round(float(b), 4) for b in bins_symlog_np]
            dist_info["bins_real"] = [round(float(b), 4) for b in bins_real_np]
        return value, dist_info

    val = float(critic(feat).squeeze(0).item())
    return val, {
        "type": "mse",
        "value": round(val, 5),
    }


def _extract_latent_summary(world_model: WorldModel, state: RSSMState) -> dict[str, Any]:
    rssm = world_model.rssm
    deter_norm = float(state.deter.squeeze(0).norm().item())
    if rssm.stoch_type == "categorical":
        probs_t = rssm.categorical_probs(state.logits).squeeze(0)  # [C, K]
        probs_np = probs_t.detach().cpu().numpy()
        argmax_idx = [int(i) for i in np.argmax(probs_np, axis=-1)]
        tiny = float(np.finfo(np.float32).tiny)
        entropy = float(-np.sum(probs_np * np.log(np.clip(probs_np, tiny, 1.0))))
        max_entropy = float(rssm.stoch_categories * math.log(rssm.stoch_classes))
        return {
            "type": "categorical",
            "categories": int(rssm.stoch_categories),
            "classes": int(rssm.stoch_classes),
            "probs": [[round(float(v), 4) for v in row] for row in probs_np],
            "argmax": argmax_idx,
            "entropy": round(entropy, 4),
            "max_entropy": round(max_entropy, 4),
            "deter_norm": round(deter_norm, 4),
        }

    mean_np = state.mean.squeeze(0).detach().cpu().numpy()
    std_np = state.std.squeeze(0).detach().cpu().numpy()
    entropy = float(np.sum(np.log(np.clip(std_np, 1e-8, None)) + 0.5 * (1.0 + math.log(2.0 * math.pi))))
    return {
        "type": "gaussian",
        "dim": int(rssm.stoch_dim),
        "mean": [round(float(v), 4) for v in mean_np],
        "std": [round(float(v), 4) for v in std_np],
        "entropy": round(entropy, 4),
        "deter_norm": round(deter_norm, 4),
    }


def _format_architecture_summary(
    world_model: WorldModel,
    task_ac: DreamerActorCritic,
    has_explorer_actor: bool,
    config: dict[str, Any],
) -> str:
    parts: list[str] = []
    if world_model.rssm.stoch_type == "categorical":
        parts.append(
            f"Discrete {world_model.rssm.stoch_categories}×{world_model.rssm.stoch_classes} Categorical RSSM"
        )
    else:
        parts.append(f"Gaussian {world_model.rssm.stoch_dim}-d RSSM")
    model_cfg = config.get("model") or {}
    mlp_norm = str(model_cfg.get("mlp_norm", "none"))
    mlp_act = str(model_cfg.get("mlp_activation", "elu"))
    if mlp_norm != "none" or mlp_act != "elu":
        parts.append(f"{mlp_norm.upper()}+{mlp_act.upper()} MLPs")
    if task_ac.critic.critic_type == "twohot":
        parts.append(f"Symlog Two-Hot {int(task_ac.critic.bins.numel())}-Bin Critic")
    else:
        parts.append("Scalar MSE Critic")
    if has_explorer_actor:
        parts.append("Decoupled Plan2Explore")
    elif (config.get("exploration") or {}).get("enabled", False):
        parts.append("Coupled Plan2Explore")
    return " · ".join(parts)


class DreamInspectorEngine:
    """Interactive world-model & actor-critic inspection engine for MiniDreamer checkpoints."""

    VALID_POLICIES = ("greedy", "stoch", "explorer")

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        env_id: str | None = None,
        device: str | torch.device | None = None,
        seed: int = 100,
        horizon: int = 15,
        top_down_tile_size: int = 12,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device if isinstance(device, torch.device) else get_device(device)
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1 or horizon > 30:
            raise ValueError(f"horizon must be an integer in [1, 30], got {horizon!r}.")
        self.default_horizon = int(horizon)
        self.top_down_tile_size = max(4, int(top_down_tile_size))

        payload = load_checkpoint_payload(self.checkpoint_path, map_location=self.device)
        if "model_state" not in payload or "actor_critic_state" not in payload:
            raise ValueError(
                f"Checkpoint '{self.checkpoint_path}' must be a MiniDreamer Dreamer checkpoint "
                "containing both 'model_state' and 'actor_critic_state'."
            )

        self.config: dict[str, Any] = payload["config"]
        self.checkpoint_metadata: dict[str, Any] = payload.get("metadata") or {}
        self.action_dim = _infer_action_dim_from_payload(payload)
        self.action_names = _resolve_action_names(self.config, self.action_dim)

        self.world_model = WorldModel.from_config(self.config, action_dim=self.action_dim).to(self.device)
        self.world_model.load_state_dict(payload["model_state"])
        self.world_model.eval()

        self.task_actor_critic = DreamerActorCritic.from_config(
            self.config, action_dim=self.action_dim
        ).to(self.device)
        self.task_actor_critic.load_state_dict(payload["actor_critic_state"])
        self.task_actor_critic.eval()

        self.explorer_actor_critic = load_dreamer_explorer_actor_critic_from_payload(
            payload, self.world_model, device=self.device
        )
        if self.explorer_actor_critic is not None:
            self.explorer_actor_critic.eval()

        self.explorer_ensemble = load_dreamer_explorer_from_payload(
            payload, self.config, self.action_dim, device=self.device
        )
        if self.explorer_ensemble is not None:
            self.explorer_ensemble.eval()

        env_cfg = dict(self.config.get("env") or {})
        resolved_env_id = env_id if env_id is not None else str(env_cfg.get("id", "MiniGrid-FourRooms-v0"))
        self.env_id = validate_env_id(resolved_env_id)
        resize = tuple(int(x) for x in env_cfg.get("resize", (64, 64)))
        action_names_cfg = action_names_from_config(env_cfg)
        if action_names_cfg is not None and len(action_names_cfg) != self.action_dim:
            action_names_cfg = None

        self.env = make_env(
            env_id=self.env_id,
            seed=int(seed),
            resize=resize,
            normalize_obs=bool(env_cfg.get("normalize_obs", True)),
            rgb_partial_obs=bool(env_cfg.get("rgb_partial_obs", True)),
            image_only=bool(env_cfg.get("image_only", True)),
            action_names=action_names_cfg,
        )
        if self.env.action_space.n != self.action_dim:
            self.env.close()
            raise ValueError(
                f"Checkpoint action_dim={self.action_dim} does not match env '{self.env_id}' "
                f"action_space.n={self.env.action_space.n}."
            )

        self.discount = float((self.config.get("actor_critic") or {}).get("discount", 0.99))
        self.seed = int(seed)
        self.step_idx = 0
        self.current_obs: np.ndarray = np.zeros((64, 64, 3), dtype=np.float32)
        self.prev_state: RSSMState | None = None
        self.prev_action: int | None = None
        self.state: RSSMState = self.world_model.initial_state(1)
        self.last_action: int | None = None
        self.last_policy: str | None = None
        self.last_reward = 0.0
        self.cumulative_return = 0.0
        self.terminated = False
        self.truncated = False
        self.done = False
        self.history: list[dict[str, Any]] = []
        self._cached_recon_state: RSSMState | None = None
        self._cached_recon_hwc: np.ndarray | None = None
        self._stoch_rng = torch.Generator(device="cpu")
        self._stoch_rng.manual_seed(0)

        self.reset(seed=self.seed, return_snapshot=False)

    def rollout_persistent_mask(self, seed: int, mask_target: str, max_steps: int = 80) -> dict:
        """Independent greedy rollout; leaves the live episode and RNG untouched."""
        from .behavioural import rollout
        validate_mask(mask_target)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**31-1:
            raise ValueError("seed must be an integer in [0, 2147483647]")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not 1 <= max_steps <= 200:
            raise ValueError("max_steps must be an integer in [1, 200]")
        result = rollout(self, seed, "mask:"+mask_target, max_steps, frames=True)
        result.pop("values")
        result["mask_target"] = mask_target
        result["capped"] = not result["solved"] and result["steps"] == max_steps
        baseline = rollout(self, seed, "normal", max_steps)
        result["normal"] = {key: baseline[key] for key in ("solved", "steps", "key_picked", "door_opened")}
        return result

    def close(self) -> None:
        if self.env is not None:
            self.env.close()

    def metadata(self) -> dict[str, Any]:
        modules: list[torch.nn.Module] = [self.world_model, self.task_actor_critic]
        if self.explorer_actor_critic is not None:
            modules.append(self.explorer_actor_critic)
        if self.explorer_ensemble is not None:
            modules.append(self.explorer_ensemble)
        param_count = sum(int(p.numel()) for m in modules for p in m.parameters())

        model_cfg = self.config.get("model") or {}
        meta: dict[str, Any] = {
            "checkpoint_name": self.checkpoint_path.name,
            "env_id": self.env_id,
            "action_dim": self.action_dim,
            "action_names": list(self.action_names),
            "stoch_type": self.world_model.rssm.stoch_type,
            "stoch_categories": int(self.world_model.rssm.stoch_categories),
            "stoch_classes": int(self.world_model.rssm.stoch_classes),
            "stoch_dim": int(self.world_model.rssm.stoch_dim),
            "deter_dim": int(self.world_model.rssm.deter_dim),
            "feature_dim": int(self.world_model.feature_dim),
            "mlp_norm": str(model_cfg.get("mlp_norm", "none")),
            "mlp_activation": str(model_cfg.get("mlp_activation", "elu")),
            "critic_type": self.task_actor_critic.critic.critic_type,
            "has_decoder": self.world_model.decoder is not None,
            "has_explorer_actor": self.explorer_actor_critic is not None,
            "has_explorer_ensemble": self.explorer_ensemble is not None,
            "training_seed": (self.config.get("project") or {}).get("seed"),
            "env_steps": self.checkpoint_metadata.get("env_steps"),
            "wm_updates": self.checkpoint_metadata.get("wm_updates"),
            "ac_updates": self.checkpoint_metadata.get("ac_updates"),
            "param_count": param_count,
            "default_horizon": self.default_horizon,
            "architecture_summary": _format_architecture_summary(
                self.world_model,
                self.task_actor_critic,
                self.explorer_actor_critic is not None,
                self.config,
            ),
            "honesty_note": (
                "MiniDreamer is a Dreamer-style world-model agent using selected DreamerV3 stabilization "
                "components (32×32 categorical RSSM, 1% unimix, KL balancing, RMSNorm+SiLU MLPs, symlog "
                "two-hot 255-bin critic, EMA return normalization) + decoupled Plan2Explore — not full official DreamerV3."
            ),
        }
        if self.task_actor_critic.critic.critic_type == "twohot":
            bins = self.task_actor_critic.critic.bins.detach().cpu()
            bins_real = symexp(bins, max_abs=self.task_actor_critic.critic.max_abs)
            meta["critic_bins_symlog"] = [round(float(b), 4) for b in bins.numpy()]
            meta["critic_bins_real"] = [round(float(b), 4) for b in bins_real.numpy()]
        return meta

    def _render_top_down_png(self) -> str | None:
        unwrapped = getattr(self.env, "unwrapped", None)
        get_frame = getattr(unwrapped, "get_frame", None)
        if not callable(get_frame):
            return None
        try:
            frame = get_frame(highlight=True, tile_size=self.top_down_tile_size)
        except TypeError:
            try:
                frame = get_frame()
            except Exception:
                return None
        except Exception:
            return None
        if frame is None:
            return None
        return encode_rgb_png_base64(frame)

    def _agent_pose(self) -> dict[str, Any]:
        unwrapped = getattr(self.env, "unwrapped", None)
        pos = getattr(unwrapped, "agent_pos", None)
        direction = getattr(unwrapped, "agent_dir", None)
        out: dict[str, Any] = {}
        if pos is not None:
            out["agent_pos"] = [int(pos[0]), int(pos[1])]
        if direction is not None:
            out["agent_dir"] = int(direction)
        return out

    def _select_actor(self, policy: str) -> tuple[DreamerActorCritic, bool]:
        if policy not in self.VALID_POLICIES:
            raise ValueError(f"Unsupported policy {policy!r}; expected one of {self.VALID_POLICIES}.")
        if policy == "explorer":
            if self.explorer_actor_critic is None:
                raise ValueError("This checkpoint does not include a decoupled explorer actor.")
            return self.explorer_actor_critic, False
        if policy == "stoch":
            return self.task_actor_critic, False
        return self.task_actor_critic, True

    def _sample_action_from_probs(self, probs: torch.Tensor, deterministic: bool) -> int:
        if deterministic:
            return int(torch.argmax(probs, dim=-1).item())
        probs_cpu = probs.detach().float().cpu().reshape(-1)
        probs_cpu = probs_cpu / probs_cpu.sum().clamp_min(1e-12)
        idx = torch.multinomial(probs_cpu, num_samples=1, generator=self._stoch_rng)
        return int(idx.item())

    def _record_history_entry(self) -> None:
        with torch.no_grad():
            feat = self.state.features()
            v_task = float(self.task_actor_critic.critic(feat).squeeze(0).item())
            v_exp = (
                float(self.explorer_actor_critic.critic(feat).squeeze(0).item())
                if self.explorer_actor_critic is not None
                else None
            )
            recon_hwc: np.ndarray | None = None
            recon_mse: float | None = None
            if self.world_model.decoder is not None:
                recon_hwc = self.world_model.decoder(feat).squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
                recon_mse = float(np.mean((recon_hwc - self.current_obs) ** 2))
            self._cached_recon_state = self.state
            self._cached_recon_hwc = recon_hwc
            latent = _extract_latent_summary(self.world_model, self.state)
        goal_info = _check_goal_pixels(self.current_obs)
        self.history.append(
            {
                "step": self.step_idx,
                "v_task": round(v_task, 5),
                "v_explorer": round(v_exp, 5) if v_exp is not None else None,
                "goal_visible": bool(goal_info["goal_visible"]),
                "reward": round(self.last_reward, 5),
                "cumulative_return": round(self.cumulative_return, 5),
                "action": self.last_action,
                "action_name": (
                    self.action_names[self.last_action]
                    if self.last_action is not None and 0 <= self.last_action < len(self.action_names)
                    else None
                ),
                "recon_mse": round(recon_mse, 6) if recon_mse is not None else None,
                "latent_entropy": latent["entropy"],
            }
        )

    def reset(self, seed: int | None = None, *, return_snapshot: bool = True) -> dict[str, Any] | None:
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > 2**31 - 1:
                raise ValueError(f"seed must be an integer in [0, {2**31 - 1}], got {seed!r}.")
            self.seed = int(seed)
        obs, _ = self.env.reset(seed=self.seed)
        self.env.action_space.seed(self.seed)
        self._stoch_rng.manual_seed(self.seed)

        self.current_obs = np.asarray(obs, dtype=np.float32)
        self.step_idx = 0
        self.prev_state = None
        self.prev_action = None
        self.last_action = None
        self.last_policy = None
        self.last_reward = 0.0
        self.cumulative_return = 0.0
        self.terminated = False
        self.truncated = False
        self.done = False
        self.history = []

        with torch.no_grad():
            init_state = self.world_model.initial_state(1)
            self.state = self.world_model.posterior_step(
                init_state, None, self.current_obs, sample=False
            )

        self._record_history_entry()
        if not return_snapshot:
            return None
        return self.snapshot()

    def choose_action(self, policy_spec: str) -> int:
        if policy_spec == "agent_greedy":
            actor_ac, deterministic = self._select_actor("greedy")
        elif policy_spec == "agent_stoch":
            actor_ac, deterministic = self._select_actor("stoch")
        elif policy_spec == "explorer":
            actor_ac, deterministic = self._select_actor("explorer")
        else:
            raise ValueError(
                f"Unsupported policy action {policy_spec!r}; expected 'agent_greedy', 'agent_stoch', or 'explorer'."
            )
        with torch.no_grad():
            dist = actor_ac.actor(self.state.features())
            return self._sample_action_from_probs(dist.probs, deterministic=deterministic)

    def step(
        self,
        action: int | str,
        *,
        policy: str = "greedy",
        erase_goal: bool = False,
        mask_target: str | None = None,
        horizon: int | None = None,
        return_snapshot: bool = True,
    ) -> dict[str, Any] | None:
        if self.done:
            raise RuntimeError("Episode is already done; call reset() before stepping again.")
        if mask_target is not None:
            validate_mask(mask_target)

        if isinstance(action, bool):
            raise ValueError("action must be an integer action ID or policy string, not bool.")
        if isinstance(action, str):
            action_id = self.choose_action(action)
            chosen_policy = action
        elif isinstance(action, (int, np.integer)):
            action_id = int(action)
            if action_id < 0 or action_id >= self.action_dim:
                raise ValueError(
                    f"action ID {action_id} out of range [0, {self.action_dim - 1}]."
                )
            chosen_policy = "manual"
        else:
            raise ValueError(f"Unsupported action type: {type(action)!r}.")

        prev_state = self.state
        obs, reward, terminated, truncated, _ = self.env.step(action_id)
        self.current_obs = np.asarray(obs, dtype=np.float32)
        self.prev_state = prev_state
        self.prev_action = action_id
        self.last_action = action_id
        self.last_policy = chosen_policy
        self.last_reward = float(reward)
        self.cumulative_return += float(reward)
        self.terminated = bool(terminated)
        self.truncated = bool(truncated)
        self.done = bool(terminated or truncated)
        self.step_idx += 1

        with torch.no_grad():
            self.state = self.world_model.posterior_step(
                prev_state, action_id, self.current_obs, sample=False
            )

        self._record_history_entry()
        if not return_snapshot:
            return None
        return self.snapshot(erase_goal=erase_goal, mask_target=mask_target, policy=policy, horizon=horizon)

    def _imagine_dream(
        self,
        start_state: RSSMState,
        *,
        policy: str,
        horizon: int,
        quantize_colors: int | None = None,
        sample: bool = False,
        decoded_frames: list | None = None,
    ) -> dict[str, Any]:
        actor_ac, deterministic = self._select_actor(policy)
        # Use a local deterministic generator seeded by step so normal vs. counterfactual dreams
        # compare cleanly even under stochastic rollout mode.
        rollout_rng = torch.Generator(device="cpu")
        rollout_rng.manual_seed(self.seed * 1009 + self.step_idx * 17 + 7)

        cur_state = start_state.detach()
        steps_out: list[dict[str, Any]] = []
        rewards: list[float] = []
        done_probs: list[float] = []
        alive = 1.0
        discounted_return = 0.0

        with torch.no_grad():
            for h in range(1, horizon + 1):
                feat = cur_state.features()
                dist = actor_ac.actor(feat)
                probs = dist.probs.squeeze(0)
                if deterministic:
                    act_id = int(torch.argmax(probs, dim=-1).item())
                else:
                    p_cpu = probs.detach().float().cpu()
                    p_cpu = p_cpu / p_cpu.sum().clamp_min(1e-12)
                    act_id = int(torch.multinomial(p_cpu, num_samples=1, generator=rollout_rng).item())
                act_prob = float(probs[act_id].item())

                act_t = torch.tensor([act_id], dtype=torch.long, device=self.device)
                next_state, _ = self.world_model.rssm.imagine(cur_state, act_t, sample=sample)
                next_feat = next_state.features()
                r_hat = float(self.world_model.reward_head(next_feat).squeeze().item())
                p_done = float(torch.sigmoid(self.world_model.done_head(next_feat).squeeze()).item())
                v_next = float(self.task_actor_critic.critic(next_feat).squeeze().item())

                frame_png: str | None = None
                if self.world_model.decoder is not None:
                    decoded = (
                        self.world_model.decoder(next_feat)
                        .squeeze(0)
                        .permute(1, 2, 0)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    frame_png = encode_rgb_png_base64(decoded, quantize_colors=quantize_colors)
                    if decoded_frames is not None:
                        decoded_frames.append(decoded)

                discounted_return += (self.discount ** (h - 1)) * alive * r_hat
                alive *= max(0.0, 1.0 - p_done)

                rewards.append(r_hat)
                done_probs.append(p_done)
                steps_out.append(
                    {
                        "h": h,
                        "action": act_id,
                        "action_name": self.action_names[act_id],
                        "action_prob": round(act_prob, 4),
                        "reward": round(r_hat, 5),
                        "done_prob": round(p_done, 5),
                        "v_task": round(v_next, 5),
                        "frame_png": frame_png,
                    }
                )
                cur_state = next_state

        peak_idx = int(np.argmax(rewards)) if rewards else 0
        return {
            "horizon": horizon,
            "policy": policy,
            "steps": steps_out,
            "peak_reward": round(float(max(rewards)), 5) if rewards else 0.0,
            "peak_reward_step": peak_idx + 1 if rewards else 0,
            "peak_done_prob": round(float(max(done_probs)), 5) if done_probs else 0.0,
            "cumulative_discounted_reward": round(float(discounted_return), 5),
        }

    def _sampled_dreams(self, state, *, policy, horizon, quantize_colors):
        branches, frames = [], []
        for index in range(3):
            seed = (self.seed * 1000003 + self.step_idx * 1009 + index * 97 + 31) % (2**63 - 1)
            decoded = []
            device_type = self.device.type
            devices = [] if device_type == "cpu" else [self.device.index or 0]
            with torch.random.fork_rng(devices=devices, device_type=device_type):
                torch.random.default_generator.manual_seed(seed)
                if device_type == "cuda":
                    torch.cuda.default_generators[devices[0]].manual_seed(seed)
                elif device_type == "mps":
                    torch.mps.manual_seed(seed)
                branch = self._imagine_dream(state.detach(), policy=policy, horizon=horizon,
                    quantize_colors=quantize_colors, sample=True, decoded_frames=decoded)
            branch.update(branch_index=index, seed=seed)
            branches.append(branch)
            frames.append(decoded)
        divergence = []
        for h in range(horizon):
            divergence.append({"h": h + 1,
                "pixel_std": float(np.std([f[h] for f in frames], axis=0).mean()) if frames[0] else None,
                "reward_std": float(np.std([b["steps"][h]["reward"] for b in branches])),
                "v_task_std": float(np.std([b["steps"][h]["v_task"] for b in branches]))})
        return branches, divergence

    def _inspect_branch(
        self,
        obs_hwc: np.ndarray,
        state: RSSMState,
        *,
        policy: str,
        horizon: int,
        include_dream: bool = True,
        include_bin_arrays: bool = True,
        quantize_colors: int | None = None,
    ) -> dict[str, Any]:
        with torch.no_grad():
            feat = state.features()
            recon_hwc: np.ndarray | None = None
            recon_png: str | None = None
            if self.world_model.decoder is not None:
                if state is self._cached_recon_state and self._cached_recon_hwc is not None:
                    recon_hwc = self._cached_recon_hwc
                else:
                    recon_hwc = (
                        self.world_model.decoder(feat)
                        .squeeze(0)
                        .permute(1, 2, 0)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                recon_png = encode_rgb_png_base64(recon_hwc, quantize_colors=quantize_colors)

            v_task, critic_dist = _extract_critic_dist(
                self.task_actor_critic.critic, feat, include_bin_arrays=include_bin_arrays
            )
            v_explorer: float | None = None
            explorer_probs: list[float] | None = None
            explorer_entropy: float | None = None
            if self.explorer_actor_critic is not None:
                v_explorer = round(float(self.explorer_actor_critic.critic(feat).squeeze(0).item()), 5)
                exp_dist = self.explorer_actor_critic.actor(feat)
                explorer_probs = [round(float(p), 5) for p in exp_dist.probs.squeeze(0).detach().cpu().numpy()]
                explorer_entropy = round(float(exp_dist.entropy().squeeze(0).item()), 4)

            task_dist = self.task_actor_critic.actor(feat)
            task_probs = [round(float(p), 5) for p in task_dist.probs.squeeze(0).detach().cpu().numpy()]
            task_entropy = round(float(task_dist.entropy().squeeze(0).item()), 4)
            latent = _extract_latent_summary(self.world_model, state)

        green_summary = _summarize_recon_green(obs_hwc, recon_hwc)
        dream = (
            self._imagine_dream(
                state, policy=policy, horizon=horizon, quantize_colors=quantize_colors
            )
            if include_dream
            else None
        )
        if dream is not None:
            dream["sampled_branches"], dream["divergence"] = self._sampled_dreams(
                state, policy=policy, horizon=horizon, quantize_colors=quantize_colors)
        return {
            "obs_png": encode_rgb_png_base64(obs_hwc),
            "recon_png": recon_png,
            "recon_mse": green_summary["recon_mse"],
            "green_summary": green_summary,
            "v_task": round(v_task, 5),
            "v_explorer": v_explorer,
            "critic_dist": critic_dist,
            "task_action_probs": task_probs,
            "task_action_entropy": task_entropy,
            "explorer_action_probs": explorer_probs,
            "explorer_action_entropy": explorer_entropy,
            "latent": latent,
            "dream": dream,
        }

    def compute_counterfactual(
        self,
        *,
        policy: str = "greedy",
        horizon: int | None = None,
        include_dream: bool = True,
        include_bin_arrays: bool = True,
        quantize_colors: int | None = None,
        normal_branch: dict[str, Any] | None = None,
        mask_target: str = "green",
    ) -> dict[str, Any]:
        """Fork the posterior from its preceding state using a masked observation."""
        resolved_horizon = self.default_horizon if horizon is None else int(horizon)
        if resolved_horizon < 1 or resolved_horizon > 30:
            raise ValueError(f"horizon must be in [1, 30], got {resolved_horizon}.")

        erased_obs, pixels_painted = mask_observation(self.current_obs, mask_target)
        with torch.no_grad():
            if self.prev_state is None or self.prev_action is None:
                base_state = self.world_model.initial_state(1)
                cf_state = self.world_model.posterior_step(
                    base_state, None, erased_obs, sample=False
                )
            else:
                cf_state = self.world_model.posterior_step(
                    self.prev_state, self.prev_action, erased_obs, sample=False
                )

        cf_branch = self._inspect_branch(
            erased_obs,
            cf_state,
            policy=policy,
            horizon=resolved_horizon,
            include_dream=include_dream,
            include_bin_arrays=include_bin_arrays,
            quantize_colors=quantize_colors,
        )
        ref_branch = (
            normal_branch
            if normal_branch is not None
            else self._inspect_branch(
                self.current_obs,
                self.state,
                policy=policy,
                horizon=resolved_horizon,
                include_dream=include_dream,
                include_bin_arrays=include_bin_arrays,
                quantize_colors=quantize_colors,
            )
        )
        delta_v = round(float(cf_branch["v_task"] - ref_branch["v_task"]), 5)
        p_norm = np.asarray(ref_branch["task_action_probs"], dtype=np.float64)
        p_cf = np.asarray(cf_branch["task_action_probs"], dtype=np.float64)
        action_tv = round(float(0.5 * np.sum(np.abs(p_cf - p_norm))), 5)

        delta: dict[str, Any] = {
            "v_task": delta_v,
            "action_tv_shift": action_tv,
        }
        if cf_branch["dream"] is not None and ref_branch["dream"] is not None:
            delta["peak_dream_reward"] = round(
                float(cf_branch["dream"]["peak_reward"] - ref_branch["dream"]["peak_reward"]), 5
            )
            delta["peak_dream_done"] = round(
                float(cf_branch["dream"]["peak_done_prob"] - ref_branch["dream"]["peak_done_prob"]), 5
            )

        return {
            "pixels_painted": int(pixels_painted),
            "mask_target": mask_target,
            "branch": cf_branch,
            "delta": delta,
        }

    def snapshot(
        self,
        *,
        erase_goal: bool = False,
        mask_target: str | None = None,
        policy: str = "greedy",
        horizon: int | None = None,
        include_dream: bool = True,
        include_bin_arrays: bool = True,
        include_history: bool = True,
        include_metadata: bool = True,
        quantize_colors: int | None = None,
    ) -> dict[str, Any]:
        mask_target = validate_mask(mask_target if mask_target is not None else ("green" if erase_goal else "none"))
        resolved_horizon = self.default_horizon if horizon is None else int(horizon)
        if resolved_horizon < 1 or resolved_horizon > 30:
            raise ValueError(f"horizon must be in [1, 30], got {resolved_horizon}.")
        # Validate policy upfront even when include_dream is False.
        self._select_actor(policy)

        normal_branch = self._inspect_branch(
            self.current_obs,
            self.state,
            policy=policy,
            horizon=resolved_horizon,
            include_dream=include_dream,
            include_bin_arrays=include_bin_arrays,
            quantize_colors=quantize_colors,
        )
        counterfactual = (
            self.compute_counterfactual(
                policy=policy,
                horizon=resolved_horizon,
                include_dream=include_dream,
                include_bin_arrays=include_bin_arrays,
                quantize_colors=quantize_colors,
                normal_branch=normal_branch,
                mask_target=mask_target,
            )
            if mask_target != "none"
            else None
        )

        goal_info = normal_branch["green_summary"]
        snap: dict[str, Any] = {
            "seed": self.seed,
            "step": self.step_idx,
            "last_action": self.last_action,
            "last_action_name": (
                self.action_names[self.last_action]
                if self.last_action is not None and 0 <= self.last_action < len(self.action_names)
                else None
            ),
            "last_policy": self.last_policy,
            "last_reward": round(self.last_reward, 5),
            "cumulative_return": round(self.cumulative_return, 5),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "done": self.done,
            "goal_visible": bool(goal_info["goal_visible"]),
            "green_pixel_count": int(goal_info["green_pixel_count"]),
            "policy": policy,
            "erase_goal": mask_target != "none",
            "mask_target": mask_target,
            "horizon": resolved_horizon,
            "top_down_png": self._render_top_down_png(),
            **self._agent_pose(),
            "normal": normal_branch,
            "counterfactual": counterfactual,
        }
        if include_history:
            snap["history"] = list(self.history)
        if include_metadata:
            snap["metadata"] = self.metadata()
        return snap
