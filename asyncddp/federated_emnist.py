"""Official TFF EMNIST-62, preserving writers without a TensorFlow dependency.

The HDF5 release and SHA256 are pinned to TFF v0.13.1's load_data(False).
Pixels retain TFF orientation and default to the archive polarity (one is
background). Callers may invert polarity without fitting any statistics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

URL = "https://storage.googleapis.com/tff-datasets-public/fed_emnist.tar.bz2"
ARCHIVE_SHA256 = "fe1ed5a502cea3a952eb105920bff8cffb32836b5173cb18a57a32c3606f3ea0"
FILES = ("fed_emnist_train.h5", "fed_emnist_test.h5")
SOURCE = "https://github.com/google-parfait/tensorflow-federated/blob/v0.13.1/tensorflow_federated/python/simulation/datasets/emnist.py"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_data(directory: Path) -> dict:
    """Verify the official archive and atomically unpack only its two HDF5s."""
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "fed_emnist.tar.bz2"
    if not archive.exists():
        descriptor, temporary = tempfile.mkstemp(prefix=".emnist-", dir=directory)
        try:
            with os.fdopen(descriptor, "wb") as target, urlopen(URL, timeout=60) as response:
                shutil.copyfileobj(response, target)
            if file_hash(Path(temporary)) != ARCHIVE_SHA256:
                raise ValueError("official EMNIST archive SHA256 mismatch")
            os.replace(temporary, archive)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    if file_hash(archive) != ARCHIVE_SHA256:
        raise ValueError("official EMNIST archive SHA256 mismatch")
    with tarfile.open(archive, "r:bz2") as source:
        members = {member.name.removeprefix("./"): member for member in source.getmembers()}
        for name in FILES:
            member = members.get(name)
            if member is None or not member.isfile():
                raise ValueError(f"missing regular HDF5 member: {name}")
            stream = source.extractfile(member)
            assert stream is not None
            destination = directory / name
            if destination.exists():
                # Refuse an existing altered cache; never silently overwrite it.
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
                if file_hash(destination) != digest.hexdigest():
                    raise ValueError(f"existing HDF5 differs from the official archive: {name}")
                continue
            descriptor, temporary = tempfile.mkstemp(prefix=f".{name}-", dir=directory)
            try:
                with os.fdopen(descriptor, "wb") as target:
                    shutil.copyfileobj(stream, target)
                os.replace(temporary, destination)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    return {"url": URL, "archive_sha256": ARCHIVE_SHA256, "source": SOURCE,
            "files": {name: file_hash(directory / name) for name in FILES}}


@dataclass(frozen=True)
class WriterSplit:
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]
    seed: int

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def split_writers(writers: list[str], n_train: int, n_validation: int,
                  seed: int = 20261009) -> WriterSplit:
    if (len(set(writers)) != len(writers) or n_train < 1 or n_validation < 1
            or n_train + n_validation >= len(writers)):
        raise ValueError("need distinct nonempty train, validation, and held-out test writers")
    ordered = np.random.default_rng(seed).permutation(sorted(writers)).tolist()
    return WriterSplit(tuple(ordered[:n_train]),
                       tuple(ordered[n_train:n_train + n_validation]),
                       tuple(ordered[n_train + n_validation:]), seed)


def writer_ids(directory: Path) -> list[str]:
    import h5py
    with h5py.File(directory / FILES[0], "r") as train, h5py.File(directory / FILES[1], "r") as test:
        ids = sorted(train["examples"].keys())
        if set(ids) != set(test["examples"].keys()):
            raise ValueError("official train/test writer sets do not match")
    return ids


def _read_writers(path: Path, writers: tuple[str, ...], *,
                  zero_background: bool = False) -> tuple[TensorDataset, list[list[int]]]:
    import h5py
    images, targets, partitions, offset = [], [], [], 0
    with h5py.File(path, "r") as source:
        for writer in writers:
            group = source["examples"][writer]
            pixels = np.asarray(group["pixels"], dtype=np.float32)
            labels = np.asarray(group["label"])
            if (pixels.ndim != 3 or pixels.shape[1:] != (28, 28)
                    or labels.shape != (len(pixels),) or len(labels) == 0
                    or not np.issubdtype(labels.dtype, np.integer)
                    or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1
                    or labels.min() < 0 or labels.max() > 61):
                raise ValueError(f"invalid EMNIST-62 data for writer {writer}")
            if zero_background:
                pixels = 1.0 - pixels
            images.append(torch.from_numpy(pixels).unsqueeze(1))
            targets.append(torch.from_numpy(labels.astype(np.int64)))
            partitions.append(list(range(offset, offset + len(labels))))
            offset += len(labels)
    return TensorDataset(torch.cat(images), torch.cat(targets)), partitions


def load_pilot(directory: Path, split: WriterSplit, batch_size: int = 32,
               seed: int = 1, *, zero_background: bool = False) -> tuple[tuple, dict]:
    """Train on train-writer train portions; validate on held-out writers only.

    The official test portions of training writers and all examples belonging
    to held-out test writers remain unused by the tuning pilot.
    """
    groups = (set(split.train), set(split.validation), set(split.test))
    if any(not group for group in groups) or any(
            groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("overlapping or empty writer split")
    if any(len(ids) != len(set(ids)) for ids in (split.train, split.validation, split.test)):
        raise ValueError("duplicate writer identity")
    if set.union(*groups) != set(writer_ids(directory)):
        raise ValueError("writer split must cover the official writer set")
    train, partitions = _read_writers(directory / FILES[0], split.train,
                                     zero_background=zero_background)
    validation, _ = _read_writers(directory / FILES[1], split.validation,
                                  zero_background=zero_background)
    loaders = [DataLoader(Subset(train, indices), batch_size=batch_size, shuffle=True,
                          generator=torch.Generator().manual_seed(seed * 100000 + i))
               for i, indices in enumerate(partitions)]
    metadata = {"writer_split": asdict(split), "writer_split_sha256": split.fingerprint(),
                "train_examples": len(train), "validation_examples": len(validation),
                "train_examples_per_writer": [len(x) for x in partitions],
                "evaluation": "held-out validation writers, official test portion",
                "preprocessing": ("float32 [0,1], 0=background after 1-x; no fitted statistics"
                                  if zero_background else
                                  "unchanged float32 [0,1], 1=background; no fitted statistics"),
                "num_classes": 62}
    return (loaders, DataLoader(validation, batch_size=256), "federated_emnist", 62), metadata
