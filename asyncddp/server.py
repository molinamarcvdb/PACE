"""Server-side aggregation: SecAgg sum → dequantize → average → update."""

from __future__ import annotations

import torch

from .client import ClientUpdate
from .model import set_model_params


def aggregate(updates: list[ClientUpdate]) -> torch.Tensor:
    """Simulate Secure Aggregation by summing noisy quantized updates.

    In real SecAgg the server only sees the sum, not individual shares.
    Here we simply add them up (functionally equivalent).
    """
    return sum(u.noisy_quantized for u in updates)  # type: ignore[return-value]


def dequantize_and_average(
    summed: torch.Tensor,
    scale: float,
    n_participating: int | float,
) -> torch.Tensor:
    """Convert summed integers back to float and average over participants.

    Args:
        summed: Sum of k noisy quantized updates (integer-valued).
        scale: Quantization scale factor (same for all clients in a round).
        n_participating: Number of clients that contributed. Fractional under
            client-side self-sampling, where the divisor is the *expected*
            contributor count q|E_t| — the realized count is secret, and the
            submitted ciphertexts include encrypted zeros from the clients
            whose coin came up 0.

    Returns:
        Average model update as a float tensor.
    """
    return (summed.float() * scale) / n_participating


def apply_update(
    global_params: torch.Tensor,
    delta_avg: torch.Tensor,
    velocity: torch.Tensor | None = None,
    server_lr: float = 1.0,
    server_momentum: float = 0.0,
    ema_params: torch.Tensor | None = None,
    alpha: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """FedAvgM server update with optional EMA shadow.

    Update rule:
        velocity_new = server_momentum * velocity + delta_avg
        global_new   = global + server_lr * velocity_new

    With server_lr=1.0 and server_momentum=0.0 (defaults), this reduces to
    plain FedAvg: global_new = global + delta_avg. Setting momentum=0.9,
    lr=1.0 reproduces the DP-FL recipe used in Kairouz et al. 2021 and is
    what stabilises training under heavy noise (variance reduction by
    ~1/(1-momentum) across rounds).

    Args:
        global_params: Current global model (flat float tensor).
        delta_avg:     Averaged dequantized update from this round.
        velocity:      Server-side velocity buffer; if None, treated as zeros.
        server_lr:     Server learning rate η_s.
        server_momentum: Server-side momentum β.
        ema_params:    Current EMA model parameters (optional).
        alpha:         EMA decay rate.

    Returns:
        Tuple of (new_global_params, new_velocity, new_ema_params).
    """
    if velocity is None:
        velocity = torch.zeros_like(delta_avg)
    new_velocity = server_momentum * velocity + delta_avg
    new_global = global_params + server_lr * new_velocity

    if ema_params is not None:
        # Post-processing property allows us to use noisy updates for EMA
        new_ema = alpha * ema_params + (1 - alpha) * new_global
    else:
        new_ema = new_global.detach().clone()

    return new_global, new_velocity, new_ema
