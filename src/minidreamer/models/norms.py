"""Dreamer MLP blocks and float32 symlog distribution utilities."""
import math
import torch
from torch import nn


def symlog(x: torch.Tensor) -> torch.Tensor:
    # Choose the sign before transforming, so the gradient at zero does not depend
    # on the derivative of abs() or clamp_min() at the origin.
    nonnegative = x >= 0
    magnitude = torch.where(nonnegative, x, -x)
    transformed = torch.log1p(magnitude)
    return torch.where(nonnegative, transformed, -transformed)


def symexp(
    x: torch.Tensor, max_abs: float = 20.0, dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out_dtype = x.dtype if dtype is None else dtype
    if not isinstance(out_dtype, torch.dtype) or not out_dtype.is_floating_point:
        raise ValueError("symexp output dtype must be floating point.")
    if (isinstance(max_abs, bool) or not isinstance(max_abs, (int, float))
            or not math.isfinite(max_abs) or max_abs <= 0):
        raise ValueError("max_abs must be finite and positive.")
    safe_bound = min(max_abs, 80.0)  # Keep float32 exponentiation finite even for wider bins.
    value = x.float().clamp(-safe_bound, safe_bound)
    nonnegative = value >= 0
    magnitude = torch.where(nonnegative, value, -value)
    transformed = magnitude.expm1()
    result = torch.where(nonnegative, transformed, -transformed)
    # Casting to half must remain finite as well.
    limit = min(torch.finfo(out_dtype).max, torch.finfo(torch.float32).max)
    return result.clamp(-limit, limit).to(out_dtype)


def twohot_encode(targets: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    if bins.ndim != 1 or bins.numel() < 2 or not torch.isfinite(bins).all() or not (bins[1:] > bins[:-1]).all():
        raise ValueError("bins must be finite, 1-D and strictly increasing, with at least two entries.")
    bins = bins.to(device=targets.device, dtype=torch.float32)
    y = symlog(targets.float()).clamp(bins[0], bins[-1])
    above = torch.searchsorted(bins, y.contiguous(), right=True).clamp(1, bins.numel() - 1)
    below = above - 1
    weight_above = ((y - bins[below]) / (bins[above] - bins[below])).clamp(0, 1)
    result = torch.zeros((*targets.shape, bins.numel()), device=targets.device, dtype=torch.float32)
    result.scatter_add_(-1, below.unsqueeze(-1), (1 - weight_above).unsqueeze(-1))
    result.scatter_add_(-1, above.unsqueeze(-1), weight_above.unsqueeze(-1))
    return result


def make_activation(name: str) -> nn.Module:
    if not isinstance(name, str):
        raise ValueError("mlp_activation must be a string.")
    if name == "elu":
        return nn.ELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError("mlp_activation must be elu or silu.")


def make_norm(name: str, dim: int, eps: float = 1e-4) -> nn.Module | None:
    if not isinstance(name, str):
        raise ValueError("mlp_norm must be a string.")
    if type(dim) is not int or dim < 1:
        raise ValueError("dim must be a positive integer.")
    if name == "none":
        return None
    if name == "rmsnorm":
        return nn.RMSNorm(dim, eps=eps)
    if name == "layernorm":
        return nn.LayerNorm(dim, eps=eps)
    raise ValueError("mlp_norm must be none, rmsnorm or layernorm.")


def hidden_layers(in_dim, hidden_dim, mlp_norm="none", mlp_activation="elu"):
    # Norm/activation initialization consumes no randomness. Keep Linear order.
    norm = make_norm(mlp_norm, hidden_dim)
    activation = make_activation(mlp_activation)
    return [nn.Linear(in_dim, hidden_dim), *([] if norm is None else [norm]), activation]


def critic_options(critic_type, num_bins, low, high):
    if not isinstance(critic_type, str) or critic_type not in ("mse", "twohot"):
        raise ValueError("critic_type must be mse or twohot.")
    if isinstance(num_bins, bool):
        raise ValueError("critic_num_bins must be an integer >= 2.")
    try:
        n = float(num_bins)
        if not math.isfinite(n) or not n.is_integer() or n < 2:
            raise ValueError()
        if isinstance(low, bool) or isinstance(high, bool):
            raise ValueError()
        low, high = float(low), float(high)
        if not math.isfinite(low) or not math.isfinite(high) or not low < high:
            raise ValueError()
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Critic bins require an integer count >= 2 and finite low < high.") from None
    return int(n), low, high
