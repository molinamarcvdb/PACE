"""CPU/MPS execution helpers; schedule, rounding and noise remain on CPU.

Device selection changes numerical execution, never the policy. MPS training
is a separate experiment backend, not bitwise comparable to historical CPU
runs. All compared arms within a cell must use the same backend.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .client import ClientUpdate, _job_randomness, clip_update, quantize
from .model import get_model_params, set_model_params


class DeviceClientRunner:
    def __init__(self, device: str = "cpu"):
        if device not in ("cpu", "mps", "cuda"):
            raise ValueError("reference training supports cpu, mps or cuda")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS requested but unavailable")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        self.device = torch.device(device)

    def __call__(self, *, client_id, model, global_params, dataloader, epochs,
                 lr, clip_norm, num_levels, sigma_local_sq, job_seed=None):
        if sigma_local_sq != 0:
            raise ValueError("reference trainer leaves all noise to the aggregate-law sampler")
        model.to(self.device)
        with _job_randomness(dataloader, job_seed):
            set_model_params(model, global_params)
            model.train()
            optimizer = torch.optim.SGD(model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()
            for _ in range(epochs):
                for images, labels in dataloader:
                    optimizer.zero_grad()
                    loss = criterion(model(images.to(self.device)), labels.to(self.device))
                    loss.backward()
                    optimizer.step()
            # CPU rounding preserves the job-keyed random stream and avoids
            # unsupported float64/int64 operations on the MPS backend.
            delta = get_model_params(model).cpu() - global_params
            rounded, scale = quantize(clip_update(delta, clip_norm), num_levels, clip_norm)
        return ClientUpdate(rounded, scale, client_id)


class DeviceEvaluator:
    def __init__(self, device: str = "cpu"):
        self.device = DeviceClientRunner(device).device

    def __call__(self, model, loader):
        model.to(self.device).eval()
        loss_sum = 0.
        total = correct = 0
        class_correct = class_total = None
        with torch.no_grad():
            for images, labels in loader:
                logits = model(images.to(self.device))
                loss_sum += nn.functional.cross_entropy(
                    logits, labels.to(self.device), reduction="sum").item()
                predictions = logits.argmax(1).cpu()
                if class_total is None:
                    class_total = np.zeros(logits.shape[1], dtype=np.int64)
                    class_correct = np.zeros_like(class_total)
                y = labels.numpy()
                matches = predictions.eq(labels).numpy()
                class_total += np.bincount(y, minlength=len(class_total))
                class_correct += np.bincount(y[matches], minlength=len(class_total))
                total += len(labels)
                correct += int(matches.sum())
        if not total:
            return 0., 0., np.array([])
        with np.errstate(invalid="ignore", divide="ignore"):
            per_class = np.where(class_total > 0, class_correct / np.maximum(class_total, 1), np.nan)
        return correct / total, loss_sum / total, per_class
