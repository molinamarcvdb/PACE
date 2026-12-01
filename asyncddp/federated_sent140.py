"""Sentiment140 with its natural user partition, on cached Gemma 4 features.

Clients are real Twitter users: a client's data are that user's own tweets,
so label and quantity skew are natural. Labels are the dataset's
emoticon-derived polarity (0 negative, 4 positive -> 0/1).

Users with at least ``min_tweets`` tweets are permuted with a fixed seed into
``n_clients`` training users and disjoint validation and test users
(unseen-user evaluation); every user keeps at most ``max_tweets`` tweets,
drawn with the same seed. Features come from ``gemma_tail.build_cache``.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .gemma_tail import RaggedFeatures, pad_collate
from .mobilenet_finetune import FeatureSplit

TRAIN_CSV = "training.1600000.processed.noemoticon.csv"


def read_users(data_dir: Path) -> dict[str, list[tuple[int, str]]]:
    users: dict[str, list[tuple[int, str]]] = {}
    with open(Path(data_dir) / TRAIN_CSV, encoding="latin-1", newline="") as stream:
        for row in csv.reader(stream):
            users.setdefault(row[4], []).append((int(row[0] == "4"), row[5]))
    return users


def make_split(users, n_clients=1000, validation_users=200, test_users=400, min_tweets=20,
               max_tweets=32, seed=20261110):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5E47]))
    eligible = sorted(u for u, tweets in users.items() if len(tweets) >= min_tweets)
    needed = n_clients + validation_users + test_users
    if len(eligible) < needed:
        raise ValueError(f"only {len(eligible)} users have >= {min_tweets} tweets; need {needed}")
    chosen = [eligible[i] for i in rng.permutation(len(eligible))[:needed]]
    groups = {"train": chosen[:n_clients], "validation": chosen[n_clients:n_clients + validation_users],
              "test": chosen[n_clients + validation_users:]}
    kept = {u: [users[u][i] for i in sorted(rng.permutation(len(users[u]))[:max_tweets])] for u in chosen}
    return groups, kept


def ordered_examples(groups, kept):
    """(group, user, label, text) in cache order: train users, then validation, then test."""
    return [(g, u, y, t) for g in ("train", "validation", "test") for u in groups[g] for y, t in kept[u]]


def split_key(examples, cut, seq_len):
    digest = hashlib.sha256(json.dumps([cut, seq_len, [(u, y, t) for _, u, y, t in examples]]).encode())
    return digest.hexdigest()[:16]


def load_sent140_split(data_dir: Path, cache_dir: Path, cut: int = 33, seq_len: int = 48,
                       batch_size: int = 16, split_seed: int = 20261110, **split_options) -> FeatureSplit:
    groups, kept = make_split(read_users(data_dir), seed=split_seed, **split_options)
    examples = ordered_examples(groups, kept)
    key = split_key(examples, cut, seq_len)
    cache = Path(cache_dir) / f"sent140_gemma4e2b_cut{cut}_s{seq_len}_{key}.npy"
    if not cache.exists():
        raise FileNotFoundError(f"{cache} missing; build it with scripts/runners/build_sent140_cache.py")
    labels = torch.tensor([y for _, _, y, _ in examples])
    data = RaggedFeatures(cache, labels, seq_len)
    position, loaders, spans = 0, [], {}
    for g in ("train", "validation", "test"):
        start = position
        for u in groups[g]:
            idx = list(range(position, position + len(kept[u])))
            position += len(idx)
            if g == "train":
                generator = torch.Generator().manual_seed(split_seed + len(loaders))
                loaders.append(DataLoader(Subset(data, idx), batch_size=batch_size, shuffle=True,
                                          generator=generator, collate_fn=pad_collate))
        spans[g] = list(range(start, position))
    sizes = np.array([len(kept[u]) for u in groups["train"]])
    positive = np.array([np.mean([y for y, _ in kept[u]]) for u in groups["train"]])
    metadata = {"dataset": "sent140", "backbone": "google/gemma-4-E2B", "cut": cut, "seq_len": seq_len,
                "n_clients": len(groups["train"]), "client_tweets_mean": float(sizes.mean()),
                "client_tweets_min": int(sizes.min()), "client_tweets_max": int(sizes.max()),
                "client_positive_share_quartiles": np.percentile(positive, [25, 50, 75]).round(3).tolist(),
                "validation_users": len(groups["validation"]), "test_users": len(groups["test"]),
                "validation_examples": len(spans["validation"]), "test_examples": len(spans["test"]),
                "split_seed": split_seed, "cache_key": key}
    # Evaluation batches of 64 keep the double-wide MLP activations small on a shared GPU; the
    # batch size changes only memory (and float summation order), not which examples are scored.
    evaluation = lambda span: DataLoader(Subset(data, span), batch_size=64, collate_fn=pad_collate)
    return FeatureSplit(loaders, evaluation(spans["validation"]), evaluation(spans["test"]), 2, metadata)
