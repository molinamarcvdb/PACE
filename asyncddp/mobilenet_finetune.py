"""Fine-tuning the tail of an ImageNet-pretrained MobileNetV3-Small.

The prefix ``features[:cut]`` is frozen and run once, in eval mode, to cache
its activations; clients then train ``features[cut:]`` plus a fresh linear
head on those cached activations. Without data augmentation this is exactly
fine-tuning the last blocks: the frozen prefix is a deterministic function
of the image. BatchNorm running statistics stay frozen at their ImageNet
values (train() keeps every BatchNorm in eval mode), so the released model
is only the clipped, noised parameter vector; BN affine weights train.

Cuts (index of the first trainable ``features`` layer):
  13  linear probe on the pooled 576-d features (frozen-backbone reference)
  12  last 1x1 conv (96->576) + head
  11  last inverted-residual block (with SE) + last conv + head

Datasets plug in through ``FeatureSplit``: CIFAR-10 here (Dirichlet label
skew over synthetic clients), iNaturalist-User-120k in
``federated_inaturalist`` (natural users).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

CUTS = (11, 12, 13)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
WEIGHTS = "IMAGENET1K_V1"


def _backbone():
    from torchvision.models import mobilenet_v3_small
    return mobilenet_v3_small(weights=WEIGHTS).eval()


class MobileNetTail(nn.Module):
    """Trainable ``features[cut:]`` + global pool + fresh linear head."""

    def __init__(self, cut: int, num_classes: int):
        super().__init__()
        if cut not in CUTS:
            raise ValueError(f"cut must be one of {CUTS}")
        self.cut = cut
        backbone = _backbone()
        self.tail = nn.Sequential(*backbone.features[cut:]) if cut < 13 else nn.Identity()
        self.head = nn.Linear(576, num_classes)
        self.train()

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()  # cached features are stored as float16
        if self.cut == 12:
            # features[12] = 1x1 conv -> BN (frozen stats) -> Hardswish; the same
            # function as a matmul, much faster than CPU conv2d on 4x4 maps.
            conv, bn = self.tail[0][0], self.tail[0][1]
            y = x.flatten(2).transpose(1, 2) @ conv.weight.flatten(1).t()
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            y = nn.functional.hardswish((y - bn.running_mean) * scale + bn.bias)
            return self.head(y.mean(1))
        if self.cut < 13:
            x = self.tail(x).mean((2, 3))
        return self.head(x)


@torch.no_grad()
def extract_prefix_features(images_uint8: np.ndarray, resolution: int, device: str = "cpu",
                            batch_size: int = 256) -> dict[int, torch.Tensor]:
    """Frozen-prefix activations for every cut, float16, from NHWC uint8 images."""
    backbone = _backbone().to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out: dict[int, list[torch.Tensor]] = {cut: [] for cut in CUTS}
    for start in range(0, len(images_uint8), batch_size):
        x = torch.from_numpy(images_uint8[start:start + batch_size]).to(device)
        x = x.permute(0, 3, 1, 2).float().div(255.)
        if x.shape[-1] != resolution or x.shape[-2] != resolution:
            x = nn.functional.interpolate(x, size=(resolution, resolution), mode="bilinear",
                                          antialias=True, align_corners=False)
        x = (x - mean) / std
        for index, layer in enumerate(backbone.features):
            if index in out:
                out[index].append(x.half().cpu())
            x = layer(x)
        out[13].append(x.mean((2, 3)).half().cpu())
    return {cut: torch.cat(parts) for cut, parts in out.items()}


@dataclass
class FeatureSplit:
    """Client loaders, validation and test loaders on cached features."""
    loaders: list
    validation: DataLoader
    test: DataLoader
    num_classes: int
    metadata: dict


def balanced_dirichlet_partition(labels: np.ndarray, n_clients: int, per_client: int,
                                 alpha: float, seed: int) -> list[np.ndarray]:
    """Equal-size clients whose label mixtures are Dirichlet(alpha), drawn without replacement."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xD121]))
    classes = int(labels.max()) + 1
    pools = [list(rng.permutation(np.flatnonzero(labels == c))) for c in range(classes)]
    if n_clients * per_client > len(labels):
        raise ValueError("not enough examples for the requested partition")
    clients = []
    for _ in range(n_clients):
        p = rng.dirichlet(np.full(classes, alpha))
        chosen: list[int] = []
        while len(chosen) < per_client:
            available = np.array([len(pool) > 0 for pool in pools], dtype=float)
            weights = p * available
            if weights.sum() == 0:
                weights = available
            c = int(rng.choice(classes, p=weights / weights.sum()))
            chosen.append(int(pools[c].pop()))
        clients.append(np.asarray(chosen))
    return clients


def _digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def load_cifar10_split(data_dir: Path, cut: int, n_clients: int = 1000, alpha: float = .5,
                       resolution: int = 128, validation_per_class: int = 500,
                       batch_size: int = 16, split_seed: int = 20261110,
                       device: str = "cpu") -> FeatureSplit:
    """CIFAR-10: 5k stratified validation images held out of train; official test set."""
    import torchvision
    data_dir = Path(data_dir)
    cache = data_dir / f"cifar10_mbv3s_r{resolution}.pt"
    per_cut = data_dir / f"cifar10_mbv3s_r{resolution}_cut{cut}.pt"
    train = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=False)
    test = torchvision.datasets.CIFAR10(str(data_dir), train=False, download=False)
    if not per_cut.exists():
        if cache.exists():
            feats = torch.load(cache)
        else:
            feats = {"train": extract_prefix_features(train.data, resolution, device),
                     "test": extract_prefix_features(test.data, resolution, device)}
        for c in CUTS:  # one file per cut so workers memory-map only what they train on
            tmp = data_dir / f".cut{c}.tmp"
            torch.save({"train": feats["train"][c].contiguous(), "test": feats["test"][c].contiguous()}, tmp)
            tmp.replace(data_dir / f"cifar10_mbv3s_r{resolution}_cut{c}.pt")
        del feats
        cache.unlink(missing_ok=True)
    feats = {k: {cut: v} for k, v in torch.load(per_cut, mmap=True).items()}
    y_train = np.asarray(train.targets)
    y_test = torch.as_tensor(test.targets)
    rng = np.random.default_rng(np.random.SeedSequence([split_seed, 0x5A11]))
    validation_idx = np.concatenate([rng.permutation(np.flatnonzero(y_train == c))[:validation_per_class]
                                     for c in range(10)])
    pool_idx = np.setdiff1d(np.arange(len(y_train)), validation_idx)
    per_client = len(pool_idx) // n_clients
    parts = balanced_dirichlet_partition(y_train[pool_idx], n_clients, per_client, alpha, split_seed)
    x_train = feats["train"][cut]  # float16, memory-mapped and shared across workers
    train_set = TensorDataset(x_train, torch.as_tensor(y_train))
    loaders = []
    for client, part in enumerate(parts):
        generator = torch.Generator().manual_seed(split_seed + client)
        loaders.append(DataLoader(Subset(train_set, pool_idx[part].tolist()), batch_size=batch_size,
                                  shuffle=True, generator=generator))
    validation = DataLoader(Subset(train_set, validation_idx.tolist()), batch_size=1024)
    test_loader = DataLoader(TensorDataset(feats["test"][cut], y_test), batch_size=1024)
    label_hist = np.stack([np.bincount(y_train[pool_idx[p]], minlength=10) for p in parts])
    metadata = {"dataset": "cifar10", "backbone": f"mobilenet_v3_small/{WEIGHTS}", "cut": cut,
                "resolution": resolution, "dirichlet_alpha": alpha, "per_client": per_client,
                "validation_examples": len(validation_idx), "test_examples": len(y_test),
                "split_seed": split_seed,
                "split_sha256": _digest(validation_idx, *[pool_idx[p] for p in parts]),
                "mean_classes_per_client": float((label_hist > 0).sum(1).mean()),
                "mean_majority_fraction": float((label_hist.max(1) / label_hist.sum(1)).mean())}
    return FeatureSplit(loaders, validation, test_loader, 10, metadata)
