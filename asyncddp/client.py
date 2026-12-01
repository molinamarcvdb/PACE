"""Client-side pipeline: train → clip → quantize → add noise."""

from __future__ import annotations

from contextlib import contextmanager
from typing import NamedTuple

import torch
import torch.nn as nn

from .model import get_model_params, set_model_params
from .noise import sample_dgauss_approx, sample_discrete_gaussian


class ClientUpdate(NamedTuple):
    """Result of a single client's local computation."""

    noisy_quantized: torch.Tensor  # integer-valued noisy update
    scale_factor: float            # for dequantization
    client_id: int


def local_train(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    epochs: int,
    lr: float,
) -> None:
    """Train model on local data for a few epochs with SGD."""
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for images, labels in dataloader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()


def clip_update(delta: torch.Tensor, clip_norm: float) -> torch.Tensor:
    """Clip the model update: Δ · min(1, C / ‖Δ‖₂)."""
    norm = delta.norm(2)
    if norm > clip_norm:
        delta = delta * (clip_norm / norm)
    return delta


def quantize(
    delta: torch.Tensor,
    num_levels: int,
    clip_norm: float,
) -> tuple[torch.Tensor, float]:
    """Stochastic quantization to integers in [-num_levels, num_levels].

    Maps the continuous update (already clipped to [-clip_norm, clip_norm])
    to integer values via stochastic rounding.

    Args:
        delta: Clipped update vector (float).
        num_levels: Number of positive quantization levels.
        clip_norm: Clipping bound (used as scale reference).

    Returns:
        (int_tensor, scale_factor) where scale_factor converts back to float.
    """
    scale = clip_norm / num_levels
    scaled = delta / scale  # values in [-num_levels, num_levels]
    # Stochastic rounding
    floor_val = torch.floor(scaled)
    prob = scaled - floor_val
    random_bits = torch.rand_like(prob)
    quantized = floor_val + (random_bits < prob).float()
    return quantized.to(torch.long), scale


def add_noise(
    quantized: torch.Tensor,
    sigma_local_sq: float,
    exact: bool = False,
) -> torch.Tensor:
    """Add discrete Gaussian noise to quantized update.

    Args:
        quantized: Integer-valued tensor.
        sigma_local_sq: Per-client noise variance (σ²).
        exact: If True, use exact sampler (slow). Otherwise fast approximation.

    Returns:
        Noisy integer-valued tensor.
    """
    if sigma_local_sq <= 0:
        return quantized
    sampler = sample_discrete_gaussian if exact else sample_dgauss_approx
    noise = sampler(sigma_local_sq, quantized.shape)
    return quantized + noise


@contextmanager
def _job_randomness(dataloader, seed: int | None):
    """Key CPU Torch/shuffle randomness by job, not deferred execution order."""
    if seed is None:
        yield
        return
    if dataloader.num_workers != 0:
        raise ValueError("job-seeded training currently requires num_workers=0")
    generators = []
    for generator in (dataloader.generator, getattr(dataloader.sampler, "generator", None)):
        if generator is not None and all(generator is not other for other in generators):
            generators.append(generator)
    states = [generator.get_state() for generator in generators]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for generator in generators:
            generator.manual_seed(seed)
        try:
            yield
        finally:
            for generator, state in zip(generators, states):
                generator.set_state(state)


def run_client(
    client_id: int,
    model: nn.Module,
    global_params: torch.Tensor,
    dataloader: torch.utils.data.DataLoader,
    epochs: int,
    lr: float,
    clip_norm: float,
    num_levels: int,
    sigma_local_sq: float,
    exact_noise: bool = False,
    job_seed: int | None = None,
) -> ClientUpdate:
    """Full client pipeline: train → clip → quantize → noise.

    Args:
        client_id: Client identifier.
        model: Model architecture (weights will be overwritten).
        global_params: Model parameters fetched when this job started (flat).
        dataloader: Client's local data.
        epochs: Number of local training epochs.
        lr: Local learning rate.
        clip_norm: L2 clipping norm.
        num_levels: Quantization levels.
        sigma_local_sq: Discrete Gaussian noise variance.
        exact_noise: Whether to use exact discrete Gaussian sampler.
        job_seed: Optional CPU training/quantization seed keyed by client job.
            Exact cryptographic noise still uses fresh sampler randomness.

    Returns:
        ClientUpdate with noisy quantized delta and metadata.
    """
    with _job_randomness(dataloader, job_seed):
        set_model_params(model, global_params.clone())
        local_train(model, dataloader, epochs, lr)
        # Stale jobs subtract the model they fetched, not the current model.
        delta = get_model_params(model) - global_params
        delta = clip_update(delta, clip_norm)
        quantized, scale = quantize(delta, num_levels, clip_norm)
        noisy = add_noise(quantized, sigma_local_sq, exact=exact_noise)

    return ClientUpdate(noisy_quantized=noisy, scale_factor=scale, client_id=client_id)
