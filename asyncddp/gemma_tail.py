"""Fine-tuning the top of Gemma 4 E2B with B-only LoRA, on cached activations.

The bottom ``cut`` decoder layers are frozen and run once per example; the
top layers read only what this module caches for each token:

  hidden   the residual stream entering layer ``cut``            (H)
  pli      each top layer's per-layer input slice                (256 each)
  kv       the K/V shared from the last non-shared sliding and    (2*256 + 2*512)
           full-attention layers (Gemma 4 shares them with every
           layer from ``num_hidden_layers - num_kv_shared_layers``)
  mask     1 for a real token, 0 for padding                      (1)

Sequences are right-padded: under causal attention a real token never reads
a padded one, so a plain causal mask reproduces the model exactly, and the
classifier reads the final normalised state at the last real token.

Only the LoRA B matrices and the classification head are parameters, so they
are exactly the update vector PACE clips, quantises and noises; every frozen
weight is a buffer. A is a fixed, seeded random projection shared by all
clients, so an update is linear in what the server averages (FFA-LoRA).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

TARGETS = ("q_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _freeze_to_buffers(module: nn.Module) -> None:
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is not None:
                del sub._parameters[name]
                sub.register_buffer(name, param.detach().clone())


class BOnlyLoRA(nn.Module):
    """y = W x + (alpha / r) B (A x), with W and A fixed and B trained from zero.

    W keeps the checkpoint's bfloat16 and its product runs in bfloat16 on a GPU (the
    expensive part); the low-rank path and the sum stay in float32, so the small
    adapter contribution is not rounded away."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator):
        super().__init__()
        self.register_buffer("weight", base.weight.detach().clone().to(torch.bfloat16))
        self.register_buffer("A", torch.randn(rank, base.in_features, generator=generator) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        compute = torch.bfloat16 if x.is_cuda else torch.float32
        base = nn.functional.linear(x.to(compute), self.weight.to(compute)).float()
        return base + self.scale * nn.functional.linear(nn.functional.linear(x, self.A), self.B)


def feature_layout(sizes: list[tuple[str, int]]) -> dict[str, slice]:
    """Slices of the per-token feature vector. The sizes are read off the tensors the
    frozen model produced when the cache was built (Gemma 4 head sizes are per layer),
    and stored with the tail, so the cache and the tail always agree."""
    layout, start = {}, 0
    for name, size in sizes:
        layout[name] = slice(start, start + size)
        start += size
    layout["width"] = start
    return layout


class GemmaTail(nn.Module):
    """Top decoder layers of Gemma 4 + B-only LoRA + linear head, fed from the cache."""

    def __init__(self, tail_file: Path, num_classes: int, rank: int = 8, alpha: float = 16.,
                 targets=TARGETS, lora_seed: int = 0, unit_features: bool = True):
        super().__init__()
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4RMSNorm, Gemma4TextDecoderLayer, Gemma4TextRotaryEmbedding)
        stored = torch.load(tail_file, map_location="cpu", weights_only=False)
        config = Gemma4TextConfig(**stored["config"])
        config._attn_implementation = "sdpa"
        self.cut, self.config = stored["cut"], config
        self.layout = feature_layout(stored["layout_sizes"])
        self.layer_types = [config.layer_types[i] for i in range(self.cut, config.num_hidden_layers)]
        layers = []
        for index in range(self.cut, config.num_hidden_layers):
            layer = Gemma4TextDecoderLayer(config, index)
            layer.load_state_dict(stored["layers"][index])
            layers.append(layer.float())  # targeted projections are re-wrapped below in bfloat16
        self.layers = nn.ModuleList(layers)
        self.norm = Gemma4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm.load_state_dict(stored["norm"])
        self.rotary = Gemma4TextRotaryEmbedding(config)
        _freeze_to_buffers(self)  # every pretrained weight becomes a buffer
        generator = torch.Generator().manual_seed(lora_seed)
        for layer in self.layers:
            for name, sub in list(layer.named_modules()):
                for child_name, child in list(sub.named_children()):
                    if isinstance(child, nn.Linear) and child_name in targets:
                        setattr(sub, child_name, BOnlyLoRA(child, rank, alpha, generator))
        self.head = nn.Linear(config.hidden_size, num_classes)
        self.rank, self.alpha, self.targets = rank, alpha, tuple(targets)
        # The pooled state has norm ~130; scaling each example to unit length (a fixed,
        # data-independent map) keeps head gradients O(1), so clipping keeps their direction.
        self.unit_features = unit_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        L, (b, s, _) = self.layout, x.shape
        part = lambda name: x[..., L[name]].contiguous()  # fused attention needs aligned strides
        hidden = part("hidden")
        pli = part("pli").reshape(b, s, len(self.layers), -1)
        shared = {"sliding_attention": (part("k_sliding")[:, None], part("v_sliding")[:, None]),
                  "full_attention": (part("k_full")[:, None], part("v_full")[:, None])}
        lengths = x[..., L["mask"]].squeeze(-1).sum(1).long().clamp(min=1)
        position_ids = torch.arange(s, device=x.device)[None]
        mask = torch.ones(s, s, dtype=torch.bool, device=x.device).tril()[None, None].expand(b, 1, s, s)
        rotary = {t: self.rotary(hidden, position_ids, t) for t in set(self.layer_types)}
        for k, (layer, kind) in enumerate(zip(self.layers, self.layer_types)):
            out = layer(hidden, pli[:, :, k], shared_kv_states=shared, position_embeddings=rotary[kind],
                        attention_mask=mask, position_ids=position_ids, past_key_values=None)
            hidden = out[0] if isinstance(out, tuple) else out
        pooled = self.norm(hidden)[torch.arange(b, device=x.device), lengths - 1]
        if self.unit_features:
            pooled = nn.functional.normalize(pooled, dim=-1)
        return self.head(pooled)


@torch.no_grad()
def build_cache(model_dir: Path, texts: list[str], out_file: Path, tail_file: Path, cut: int = 33,
                seq_len: int = 48, batch_size: int = 64, device: str = "cuda") -> None:
    """Run the frozen Gemma once over ``texts``; store the features of real tokens only, as one
    float16 (tokens, width) array (memory-mappable .npy) plus per-example offsets
    (``offsets_file(out_file)``), and the top layers' weights (``tail_file``) for GemmaTail.
    ``RaggedFeatures`` restores the right padding exactly when an example is read."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()
    text = next(m for m in model.modules() if type(m).__name__ == "Gemma4TextModel")
    config = text.config
    if not cut >= config.num_hidden_layers - config.num_kv_shared_layers:
        raise ValueError("the cut must lie in the KV-shared top, so no trained layer computes K/V")
    captured, store = {}, None
    lengths = [int(n) for n in tokenizer(texts, truncation=True, max_length=seq_len,
                                          return_length=True)["length"]]
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    def hook(module, args, kwargs):
        index = index_of[id(module)]
        captured[index] = args[1]
        if index == cut:
            captured["hidden"] = args[0]
            captured["kv"] = {k: tuple(t for t in v) for k, v in kwargs["shared_kv_states"].items()}

    index_of = {id(text.layers[i]): i for i in range(cut, config.num_hidden_layers)}
    handles = [text.layers[i].register_forward_pre_hook(hook, with_kwargs=True)
               for i in range(cut, config.num_hidden_layers)]
    try:
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding="max_length",
                              truncation=True, max_length=seq_len).to(device)
            text(**batch)
            kv = captured["kv"]
            parts = [("hidden", captured["hidden"]),
                     ("pli", torch.cat([captured[i] for i in range(cut, config.num_hidden_layers)], -1)),
                     ("k_sliding", kv["sliding_attention"][0][:, 0]), ("v_sliding", kv["sliding_attention"][1][:, 0]),
                     ("k_full", kv["full_attention"][0][:, 0]), ("v_full", kv["full_attention"][1][:, 0]),
                     ("mask", batch["attention_mask"][..., None].to(torch.bfloat16))]
            if store is None:
                if any(t.shape[:2] != parts[0][1].shape[:2] for _, t in parts):
                    raise AssertionError("cached tensors must be per token: (batch, seq, width)")
                sizes = [(name, int(t.shape[-1])) for name, t in parts]
                tail = {"config": config.to_dict(), "cut": cut, "seq_len": seq_len, "layout_sizes": sizes,
                        "layers": {i: {k: v.cpu() for k, v in text.layers[i].state_dict().items()}
                                   for i in range(cut, config.num_hidden_layers)},
                        "norm": {k: v.cpu() for k, v in text.norm.state_dict().items()}}
                if Path(tail_file).exists():
                    old = torch.load(tail_file, map_location="cpu", weights_only=False)
                    if old["layout_sizes"] != sizes or old["cut"] != cut:
                        raise ValueError("existing tail file was built with another layout or cut")
                else:
                    torch.save(tail, tail_file)
                store = np.lib.format.open_memmap(str(out_file) + ".tmp.npy", mode="w+", dtype=np.float16,
                                                  shape=(int(offsets[-1]), sum(s for _, s in sizes)))
            values = torch.cat([t for _, t in parts], -1)
            real = batch["attention_mask"].sum(1).tolist()
            if real != lengths[start:start + len(real)]:
                raise AssertionError("token counts differ between the length pass and the forward pass")
            if not torch.isfinite(values).all() or values.abs().max() >= 65504:
                raise AssertionError("activation outside the float16 range")
            for row, n in enumerate(real):  # right padding: real tokens come first
                store[offsets[start + row]:offsets[start + row] + n] = values[row, :n].to(torch.float16).cpu().numpy()
    finally:
        for h in handles:
            h.remove()
    store.flush()
    del store
    np.save(offsets_file(out_file), offsets)
    Path(str(out_file) + ".tmp.npy").replace(out_file)


def offsets_file(features_file: Path) -> Path:
    return Path(str(features_file).removesuffix(".npy") + ".offsets.npy")


class RaggedFeatures(torch.utils.data.Dataset):
    """Example i: its real-token rows (tokens, width); ``pad_collate`` right-pads a batch to its
    longest example with zeros (mask channel 0), which under causal attention changes nothing."""

    def __init__(self, features_file: Path, labels: torch.Tensor, seq_len: int):
        self.rows = np.load(features_file, mmap_mode="r")
        self.offsets = np.load(offsets_file(features_file))
        if len(self.offsets) != len(labels) + 1:
            raise ValueError("offsets and labels disagree")
        self.labels, self.seq_len = labels, seq_len

    @property
    def tensors(self):
        # TensorDataset-compatible label access (loader_class_counts reads tensors[1]).
        return (None, self.labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        start, stop = int(self.offsets[i]), int(self.offsets[i + 1])
        return torch.from_numpy(np.array(self.rows[start:stop])), self.labels[i]


def pad_collate(batch):
    rows, labels = zip(*batch)
    x = torch.zeros(len(rows), max(len(r) for r in rows), rows[0].shape[1], dtype=rows[0].dtype)
    for k, r in enumerate(rows):
        x[k, :len(r)] = r
    return x, torch.stack(labels)


def lora_parameter_count(tail: GemmaTail) -> int:
    return sum(p.numel() for p in tail.parameters())
