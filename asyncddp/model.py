"""Small CNN for MNIST with flat-parameter helpers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MnistCNN(nn.Module):
    """Conv(1→16,5)→ReLU→Pool→Conv(16→32,5)→ReLU→Pool→FC(512→10). ~25K params."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5)
        self.conv2 = nn.Conv2d(16, 32, 5)
        self.fc = nn.Linear(32 * 4 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class CifarCNN(nn.Module):
    """3-layer CNN for CIFAR-10.
    Conv(3→32,3)→BN→ReLU→Pool→Conv(32→64,3)→BN→ReLU→Pool→Conv(64→64,3)→BN→ReLU→Pool→FC(64→10).
    ~110K params. Standard architecture from FedAvg/FedProx papers.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.fc = nn.Linear(64 * 4 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), 2)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class FemnistCNN(nn.Module):
    """CNN for FEMNIST (62 classes, 1-channel 28x28).

    Same backbone as MnistCNN but with wider layers and 62-class output
    to handle digits + upper/lowercase letters.  ~100K params.
    """

    def __init__(self, num_classes: int = 62) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CelebaCNN(nn.Module):
    """Simple CNN for CelebA binary classification (smiling/not).

    Input: 3-channel 84x84 (resized from original).  ~120K params.
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        # After 3 max-pools of 2: 84 -> 42 -> 21 -> 10
        self.fc = nn.Linear(64 * 10 * 10, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = F.max_pool2d(F.relu(self.bn3(self.conv3(x))), 2)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class PurchaseMLP(nn.Module):
    """3-layer MLP for Purchase-100 (600 binary features, 100 classes).

    Standard architecture from Shokri et al. (2017) and Nasr et al. (2019).
    ~83K params.  Heavily overfits: ~100% train, ~80% test.
    """

    def __init__(self, num_classes: int = 100) -> None:
        super().__init__()
        self.fc1 = nn.Linear(600, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class PretrainedLinear(nn.Module):
    """Trainable linear head on top of cached ResNet18 features.

    Only the linear head (512 -> num_classes = 5,130 params for 10 classes)
    is trainable.  Expects pre-extracted 512-dim features as input, NOT
    raw images.  Use `extract_features()` to precompute features once.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.feat_dim = 512  # ResNet18 feature dim
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    def parameters(self, recurse=True):
        """Only return trainable head parameters."""
        return self.fc.parameters()

    @staticmethod
    def extract_features(dataloader, device="cpu") -> tuple:
        """Precompute ResNet18 features for all samples in dataloader.

        Returns (features_tensor, labels_tensor).
        """
        import torchvision.models as models
        backbone = models.resnet18(weights="IMAGENET1K_V1")
        backbone.fc = nn.Identity()
        backbone.eval()
        backbone.to(device)

        all_features = []
        all_labels = []
        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(device)
                feats = backbone(images).cpu()
                all_features.append(feats)
                all_labels.append(labels)

        backbone.cpu()  # free GPU memory
        return torch.cat(all_features), torch.cat(all_labels)


class PretrainedMLP(nn.Module):
    """Trainable 2-layer MLP head on top of cached ResNet18 features.

    Higher capacity than PretrainedLinear (~134K params for 10 classes vs 5K),
    so it can memorise canaries more aggressively — useful for canary
    auditing where linear heads bottleneck the memorisation signal.
    """

    def __init__(self, num_classes: int = 10, hidden: int = 256) -> None:
        super().__init__()
        self.feat_dim = 512
        self.fc1 = nn.Linear(self.feat_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class DistilBertLinear(nn.Module):
    """Trainable linear head on top of cached DistilBERT [CLS] embeddings.

    Only the linear head (768 -> num_classes) is trainable.
    Expects pre-extracted 768-dim features as input.
    Use `extract_features()` to precompute features once.
    ~1.5K params for binary classification.
    """

    feat_dim = 768  # DistilBERT hidden size

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    def parameters(self, recurse=True):
        return self.fc.parameters()

    @staticmethod
    def extract_features(texts: list[str], batch_size: int = 256,
                         device: str = "cpu",
                         max_length: int = 128) -> torch.Tensor:
        """Extract [CLS] embeddings from DistilBERT for a list of texts.

        Optimisations vs. the naive loop:
          - Fast (Rust) tokenizer via ``DistilBertTokenizerFast``.
          - Batch sorted by token length so padding waste is minimised
            (each batch pads to its own max, not the global max).
          - fp16 forward on CUDA (DistilBERT is robust to half precision).
          - Larger default batch (256). Override via ``batch_size``.
          - tqdm progress bar.
        """
        from transformers import DistilBertTokenizerFast, DistilBertModel
        from tqdm import tqdm

        tokenizer = DistilBertTokenizerFast.from_pretrained(
            "distilbert-base-uncased")
        model = DistilBertModel.from_pretrained("distilbert-base-uncased")
        model.eval().to(device)
        if device == "cuda":
            model = model.half()

        # Tokenise once; sort indices by length so padding within a batch
        # is tight. Restore original order at the end.
        enc = tokenizer(list(texts), padding=False, truncation=True,
                        max_length=max_length)
        order = sorted(range(len(texts)),
                       key=lambda i: len(enc["input_ids"][i]))
        feats = [None] * len(texts)

        for start in tqdm(range(0, len(order), batch_size),
                          desc="DistilBERT features", unit="batch"):
            idx = order[start:start + batch_size]
            batch = tokenizer.pad(
                {"input_ids":     [enc["input_ids"][i]     for i in idx],
                 "attention_mask":[enc["attention_mask"][i] for i in idx]},
                return_tensors="pt")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                cls = model(**batch).last_hidden_state[:, 0, :].float().cpu()
            for j, src in enumerate(idx):
                feats[src] = cls[j]

        model.cpu()
        return torch.stack(feats)


def get_model_params(model: nn.Module) -> torch.Tensor:
    """Flatten all parameters to a single 1-D vector."""
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_model_params(model: nn.Module, flat: torch.Tensor) -> None:
    """Load a flat parameter vector back into the model."""
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat[offset : offset + numel].view(p.shape))
        offset += numel


def count_params(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters())
