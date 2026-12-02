#!/usr/bin/env python3
"""
CRAYON TURBO ENGINE BENCHMARK (BYOV)
====================================
Measures throughput using a user-supplied vocabulary (no internal vocab artifacts).

Usage:
    python3 bench_turbo.py
    python3 bench_turbo.py --vocab path/to/tokenizer.json
"""

import argparse
import gc
import time
from typing import List

from crayon import CrayonTokenizer


def fmt(tps: float) -> str:
    if tps >= 1e9:
        return f"{tps / 1e9:.2f}B"
    if tps >= 1e6:
        return f"{tps / 1e6:.2f}M"
    if tps >= 1e3:
        return f"{tps / 1e3:.2f}K"
    return f"{tps:.0f}"


def _build_synthetic_byov_vocab(size: int = 50000) -> List[object]:
    vocab: List[object] = [chr(i) if i < 128 else bytes([i]) for i in range(256)]
    common = [
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "The",
        "Natural", "language", "processing", "has", "advanced", "significantly",
        "Tokenization", "benchmarks", "should", "cover", "punctuation", "numbers",
        "and", "spaces", "Large", "models", "require", "efficient", "tokenization",
        "for", "both", "training", "inference", "in", "to", "of", "a", "is",
        "def", "matrix_multiply", "result", "range", "len", "return",
    ]
    vocab.extend(common)
    for i in range(max(0, size - len(vocab))):
        vocab.append(f"tok{i}")
    return vocab


def bench_fn(fn, payload, n_warmup=5, n_iter=20):
    for _ in range(n_warmup):
        res = fn(payload)
    ntok = len(res)
    gc.collect()
    gc.disable()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        res = fn(payload)
    elapsed = (time.perf_counter() - t0) / n_iter
    gc.enable()
    return elapsed, ntok


def run_benchmark(vocab_path=None, iterations=20, warmup=5):
    print("=" * 80)
    print("  CRAYON BYOV TURBO BENCHMARK")
    print("=" * 80)

    source = vocab_path if vocab_path else _build_synthetic_byov_vocab()
    tok = CrayonTokenizer(source)
    info = tok.get_info()
    print(f"Vocab source: {vocab_path or 'synthetic 50k BYOV list'} ({tok.vocab_size:,} tokens)")
    print(f"Hardware:     {info['hardware']}")

    english = (
        "The quick brown fox jumps over the lazy dog. "
        "Natural language processing has advanced significantly. "
        "Tokenization benchmarks should cover punctuation, numbers 12345, and spaces. "
        "Large language models require efficient tokenization for both training and inference. "
    )
    code = (
        "def matrix_multiply(A, B):\n"
        "    result = [[0]*len(B[0]) for _ in range(len(A))]\n"
        "    for i in range(len(A)):\n"
        "        for j in range(len(B[0])):\n"
        "            for k in range(len(B)):\n"
        "                result[i][j] += A[i][k]*B[k][j]\n"
        "    return result\n"
    )
    base = english + code

    configs = [
        ("small  (10KB) ", base * 27),
        ("medium (100KB)", base * 270),
        ("large  (1MB)  ", base * 2700),
        ("xlarge (10MB) ", base * 27000),
    ]

    best_tps = 0.0
    for name, fn in [
        ("tok.encode_numpy() [numpy int32]", tok.encode_numpy),
        ("tok.encode()       [list[int]]", tok.encode),
    ]:
        print(f"\n{'-' * 80}")
        print(f"  {name}")
        print(f"{'-' * 80}")
        print(f"  {'Case':<20} {'Size':>8} {'Tokens':>10} {'ms':>8} {'Tok/sec':>14} {'MB/s':>10}")
        for case_name, payload in configs:
            e, ntok = bench_fn(fn, payload, warmup, iterations)
            tps = ntok / e
            best_tps = max(best_tps, tps)
            mb = len(payload.encode("utf-8")) / (1024 * 1024)
            print(f"  {case_name:<20} {mb:>6.2f}MB {ntok:>10,} {e * 1000:>8.2f} {fmt(tps):>14} {mb / e:>9.1f}")

    print(f"\n{'-' * 80}")
    print("  tok.encode_batch() [numpy int32, worker pool]")
    print(f"{'-' * 80}")
    doc = english * 10
    for bs in (10, 100, 1000):
        batch = [doc] * bs
        for _ in range(3):
            tok.encode_batch(batch)
        t0 = time.perf_counter()
        for _ in range(10):
            res = tok.encode_batch(batch)
        e = (time.perf_counter() - t0) / 10
        ntok = sum(len(r) for r in res)
        tps = ntok / e
        best_tps = max(best_tps, tps)
        print(f"  batch={bs:<6} docs={bs:>5} time={e * 1000:>7.2f}ms tok/s={fmt(tps):>12}")

    print(f"\n{'=' * 80}")
    print(f"  Best verified throughput: {fmt(best_tps)} tokens/sec")
    print(f"{'=' * 80}")
    tok.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", default=None, help="Path to BYOV vocab/tokenizer file or dir")
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    raise SystemExit(run_benchmark(args.vocab, iterations=args.iterations))
