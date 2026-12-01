"""iNaturalist-User-120k (Hsu, Qi and Brown, ECCV 2020) on cached MobileNet features.

Clients are real iNaturalist users: each client's data are the photos one
person uploaded, so label skew and quantity skew are natural, not drawn.

Inputs (not downloaded here; ~186 GB for the image archive):
  image_dir  the iNaturalist 2017 ``train_val_images`` tree, laid out as
             <supercategory>/<species>/<image_id>.jpg
  split_csv  the User-120k federated training CSV released with the paper
             (google-research ``federated_vision_datasets``); it needs a user
             column and an image-id column (auto-detected below). Check the
             column names of the copy you download.

Task, to keep the DP signal usable at ~100 contributors per release:
  supercategory  13 classes (Plantae, Insecta, Aves, ...) from the directory
  topK           the K most frequent species among the selected users

Clients: users with at least ``min_images`` photos, ``n_clients`` drawn with
a fixed seed and capped at ``max_images`` photos each. Validation and test
are separate held-out users (unseen-user evaluation), never training users.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from .mobilenet_finetune import FeatureSplit, extract_prefix_features

USER_COLUMNS = ("user_id", "user", "client_id")
IMAGE_COLUMNS = ("image_id", "image", "file", "filename")


def _column(header, options, what):
    for name in options:
        if name in header:
            return name
    raise ValueError(f"split CSV has no {what} column; header is {header}")


def read_users(split_csv: Path) -> dict[str, list[str]]:
    users: dict[str, list[str]] = {}
    with open(split_csv, newline="") as stream:
        reader = csv.DictReader(stream)
        ucol = _column(reader.fieldnames, USER_COLUMNS, "user")
        icol = _column(reader.fieldnames, IMAGE_COLUMNS, "image")
        for row in reader:
            users.setdefault(row[ucol], []).append(Path(row[icol]).stem)
    return users


def index_images(image_dir: Path) -> dict[str, tuple[Path, str, str]]:
    """image stem -> (path, supercategory, species), from the archive layout."""
    index = {}
    for path in Path(image_dir).glob("*/*/*.jpg"):
        index[path.stem] = (path, path.parent.parent.name, path.parent.name)
    if not index:
        raise ValueError("no <supercategory>/<species>/<id>.jpg images under image_dir")
    return index


def _load_images(paths, resolution):
    from PIL import Image
    out = np.empty((len(paths), resolution, resolution, 3), dtype=np.uint8)
    for k, path in enumerate(paths):
        with Image.open(path) as image:
            image = image.convert("RGB")
            w, h = image.size
            s = min(w, h)
            image = image.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
            out[k] = np.asarray(image.resize((resolution, resolution), Image.BILINEAR))
    return out


def load_inat_split(image_dir: Path, split_csv: Path, cache_dir: Path, cut: int,
                    n_clients: int = 1000, task: str = "supercategory", top_k: int = 50,
                    min_images: int = 20, max_images: int = 100, validation_users: int = 200,
                    test_users: int = 400, resolution: int = 224, batch_size: int = 16,
                    split_seed: int = 20261110, device: str = "cpu") -> FeatureSplit:
    rng = np.random.default_rng(np.random.SeedSequence([split_seed, 0x1A7]))
    index = index_images(image_dir)
    users = {u: [i for i in ids if i in index] for u, ids in read_users(split_csv).items()}
    eligible = sorted(u for u, ids in users.items() if len(ids) >= min_images)
    needed = n_clients + validation_users + test_users
    if len(eligible) < needed:
        raise ValueError(f"only {len(eligible)} users have >= {min_images} indexed images; need {needed}")
    chosen = list(rng.permutation(eligible)[:needed])
    groups = {"train": chosen[:n_clients], "validation": chosen[n_clients:n_clients + validation_users],
              "test": chosen[n_clients + validation_users:]}
    per_user = {u: list(rng.permutation(users[u])[:max_images]) for u in chosen}
    if task == "supercategory":
        names = sorted({index[i][1] for u in chosen for i in per_user[u]})
        label_of = {i: names.index(index[i][1]) for u in chosen for i in per_user[u]}
    elif task == "topK":
        counts: dict[str, int] = {}
        for u in groups["train"]:
            for i in per_user[u]:
                counts[index[i][2]] = counts.get(index[i][2], 0) + 1
        names = sorted(sorted(counts, key=lambda s: (-counts[s], s))[:top_k])
        keep = set(names)
        for u in chosen:  # drop photos of other species; users may shrink
            per_user[u] = [i for i in per_user[u] if index[i][2] in keep]
        label_of = {i: names.index(index[i][2]) for u in chosen for i in per_user[u]}
    else:
        raise ValueError("task must be 'supercategory' or 'topK'")
    empty = [u for u in groups["train"] if not per_user[u]]
    if empty:
        raise ValueError(f"{len(empty)} training users have no images for this task; lower top_k's strictness")
    order = [i for g in ("train", "validation", "test") for u in groups[g] for i in per_user[u]]
    key = hashlib.sha256(json.dumps([task, top_k, resolution, order]).encode()).hexdigest()[:16]
    cache = Path(cache_dir) / f"inat_user120k_mbv3s_r{resolution}_{key}.pt"
    if not cache.exists():
        parts = []
        for start in range(0, len(order), 2048):
            batch = _load_images([index[i][0] for i in order[start:start + 2048]], resolution)
            parts.append(extract_prefix_features(batch, resolution, device)[cut])
        tmp = cache.with_suffix(".tmp")
        torch.save({"cut": cut, "features": torch.cat(parts)}, tmp)
        tmp.replace(cache)
    stored = torch.load(cache, mmap=True)
    if stored["cut"] != cut:
        raise ValueError("cached features were extracted for another cut")
    data = TensorDataset(stored["features"], torch.tensor([label_of[i] for i in order]))
    position, loaders, spans = 0, [], {}
    for g in ("train", "validation", "test"):
        start = position
        for u in groups[g]:
            idx = list(range(position, position + len(per_user[u])))
            position += len(idx)
            if g == "train":
                generator = torch.Generator().manual_seed(split_seed + len(loaders))
                loaders.append(DataLoader(Subset(data, idx), batch_size=batch_size, shuffle=True,
                                          generator=generator))
        spans[g] = list(range(start, position))
    sizes = np.array([len(per_user[u]) for u in groups["train"]])
    metadata = {"dataset": f"inaturalist_user120k/{task}", "classes": names, "cut": cut,
                "resolution": resolution, "n_clients": n_clients, "min_images": min_images,
                "max_images": max_images, "client_images_mean": float(sizes.mean()),
                "client_images_min": int(sizes.min()), "client_images_max": int(sizes.max()),
                "validation_users": validation_users, "test_users": test_users,
                "validation_examples": len(spans["validation"]), "test_examples": len(spans["test"]),
                "split_seed": split_seed, "cache_key": key}
    return FeatureSplit(loaders, DataLoader(Subset(data, spans["validation"]), batch_size=1024),
                        DataLoader(Subset(data, spans["test"]), batch_size=1024), len(names), metadata)
