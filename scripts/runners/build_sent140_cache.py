"""Build the Gemma 4 E2B feature cache for the Sentiment140 user split (run once, on a GPU)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from asyncddp.federated_sent140 import make_split, ordered_examples, read_users, split_key
from asyncddp.gemma_tail import build_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--cut", type=int, default=33)
    p.add_argument("--seq-len", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=0, help="smoke tests: first N examples only")
    args = p.parse_args()
    groups, kept = make_split(read_users(args.data_dir))
    examples = ordered_examples(groups, kept)
    key = split_key(examples, args.cut, args.seq_len)
    if args.limit:
        examples, key = examples[:args.limit], key + f"_first{args.limit}"
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out = args.cache_dir / f"sent140_gemma4e2b_cut{args.cut}_s{args.seq_len}_{key}.npy"
    tail = args.cache_dir / f"gemma4e2b_tail_cut{args.cut}.pt"
    print(f"{len(examples)} tweets -> {out}", flush=True)
    started = time.perf_counter()
    build_cache(args.model_dir, [t for *_, t in examples], out, tail, cut=args.cut, seq_len=args.seq_len,
                batch_size=args.batch_size)
    print(f"done in {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
