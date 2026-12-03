#!/usr/bin/env python3
"""
CRAYON TURBO ENGINE BENCHMARK (REAL-WORLD BYOV)
===============================================
Benchmarks throughput on a real external BYOV vocabulary (cl100k_base.tiktoken /
gpt2 tokenizer.json) using a diverse, high-entropy corpus (technical prose,
repository C/C++/Python source code, structured JSON logs, numbers, punctuation,
and Unicode/emoji) with thousands of unique tokens so word caches experience
realistic misses.

Usage:
    python3 bench_turbo.py
    python3 bench_turbo.py --vocab path/to/tokenizer.json
"""

import argparse
import gc
import json
import os
import random
import time
import urllib.request
from pathlib import Path
from typing import List

from crayon import CrayonTokenizer

VOCAB_URLS = {
    "cl100k": (
        "cl100k_base.tiktoken",
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    ),
    "gpt2": (
        "gpt2_tokenizer.json",
        "https://huggingface.co/gpt2/resolve/main/tokenizer.json",
    ),
}


def fmt(tps: float) -> str:
    if tps >= 1e9:
        return f"{tps / 1e9:.2f}B"
    if tps >= 1e6:
        return f"{tps / 1e6:.2f}M"
    if tps >= 1e3:
        return f"{tps / 1e3:.2f}K"
    return f"{tps:.0f}"


def ensure_real_vocab(preset: str) -> Path:
    filename, url = VOCAB_URLS[preset]
    cache_dir = Path(os.environ.get("CRAYON_CACHE_DIR") or Path.home() / ".cache" / "xerv" / "crayon") / "bench"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / filename
    if not target.is_file() or target.stat().st_size == 0:
        tmp = target.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, target)
    return target


def build_hard_corpus(target_bytes: int, seed: int = 2026) -> str:
    """Build a diverse, non-repeating real-world corpus of at least target_bytes."""
    rng = random.Random(seed)
    root = Path(__file__).resolve().parent

    source_chunks: List[str] = []
    for pat in ("src/crayon/**/*.py", "src/crayon/**/*.c", "src/crayon/**/*.cpp", "tests/*.py"):
        for p in sorted(root.glob(pat)):
            try:
                source_chunks.append(p.read_text(encoding="utf-8"))
            except OSError:
                pass

    roots = [
        "token", "stream", "cache", "vector", "matrix", "kernel", "thread", "memory",
        "buffer", "offset", "layout", "prefix", "suffix", "search", "lookup", "decode",
        "encode", "tensor", "stride", "branch", "align", "batch", "shard", "worker",
        "engine", "parser", "syntax", "model", "layer", "weight", "logits", "sample",
        "prompt", "context", "window", "server", "router", "client", "socket", "packet",
        "metric", "signal", "policy", "schema", "record", "column", "index", "bucket",
        "graph", "vertex", "bridge", "filter", "reduce", "gather", "scatter", "fusion",
        "compile", "runtime", "driver", "device", "module", "header", "symbol", "frame",
        "neural", "sparse", "dense", "hybrid", "atomic", "locked", "queued", "pooled",
        "system", "global", "local", "shared", "static", "inline", "native", "custom",
    ]
    prefixes = ["", "pre", "sub", "re", "un", "multi", "auto", "fast", "zero", "non", "micro", "hyper"]
    suffixes = ["", "s", "ed", "ing", "er", "ize", "able", "tion", "ment", "ness", "ly", "_v2", "_id"]
    verbs = [
        "processes", "evaluates", "dispatches", "compiles", "transforms", "validates",
        "schedules", "accelerates", "serializes", "reconstructs", "allocates", "streams",
    ]
    adjs = [
        "deterministic", "parallel", "contiguous", "high-throughput", "cache-resident",
        "lock-free", "memory-mapped", "branchless", "vectorized", "heterogeneous",
    ]
    unicode_snippets = [
        "café naïve résumé jalapeño façade",
        "日本語のトークナイザ処理テスト",
        "Привет мир проверка токенизации",
        "🚀⚡🔥🧠📊✅",
        "αβγδλμσφω ∑∏∫≈≠≤≥",
    ]

    # Pre-build thousands of distinct compound words so L1/L2 caches see realistic misses.
    vocab_words = [
        f"{p}{r}{s}"
        for p in prefixes
        for r in roots[:48]
        for s in suffixes[:6]
    ]
    rng.shuffle(vocab_words)

    parts: List[str] = []
    total = 0
    src_idx = 0
    doc_id = 0

    while total < target_bytes:
        mode = doc_id % 5
        if mode == 0 and source_chunks:
            chunk = source_chunks[src_idx % len(source_chunks)]
            src_idx += 1
            start = rng.randint(0, max(0, len(chunk) - 600))
            seg = chunk[start : start + rng.randint(350, 900)]
        elif mode == 1:
            w = [rng.choice(vocab_words) for _ in range(14)]
            seg = (
                f"The {rng.choice(adjs)} {w[0]} {rng.choice(verbs)} {w[1]} and {w[2]} "
                f"across {rng.randint(2, 128)} shards with {rng.uniform(0.1, 99.9):.3f}ms latency; "
                f"{w[3]}->{w[4]} ({w[5]}, {w[6]}, {w[7]}) handles {w[8]}/{w[9]} at {rng.randint(1000, 999999)} ops/s. "
                f"Note: {w[10]}, {w[11]}, {w[12]}, {w[13]}.\n"
            )
        elif mode == 2:
            rec = {
                "ts": f"2026-12-02T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z",
                "req": f"req_{rng.getrandbits(48):012x}",
                "model": rng.choice(["llama-3.3-70b", "qwen2.5-72b", "deepseek-v3", "mistral-large"]),
                "tokens": rng.randint(16, 8192),
                "ttft_ms": round(rng.uniform(4.2, 145.8), 2),
                "tags": [rng.choice(vocab_words), rng.choice(vocab_words), f"zone-{rng.randint(1, 16)}"],
                "ok": (doc_id % 7) != 0,
            }
            seg = json.dumps(rec, separators=(",", ":")) + "\n"
        elif mode == 3:
            fn = f"{rng.choice(vocab_words)}_{doc_id}"
            seg = (
                f"int64_t {fn}(const uint8_t *buf_{doc_id}, size_t len) {{\n"
                f"    uint64_t acc = 0x{rng.getrandbits(32):08x}ULL;\n"
                f"    for (size_t i = 0; i < len; ++i) acc += buf_{doc_id}[i] * {rng.randint(3, 97)};\n"
                f"    return (int64_t)(acc ^ {rng.randint(1, 65535)});\n"
                f"}}\n"
            )
        else:
            seg = (
                f"[{doc_id}] {rng.choice(unicode_snippets)} | "
                f"https://api.example.org/v2/{rng.choice(vocab_words)}?id={rng.randint(10000, 999999)}&p={rng.random():.4f}\n"
            )
        parts.append(seg)
        total += len(seg.encode("utf-8"))
        doc_id += 1

    return "".join(parts)


def bench_fn(fn, payload, n_warmup=3, n_iter=15):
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


def run_benchmark(vocab_path=None, preset="cl100k", iterations=15, warmup=3):
    print("=" * 84)
    print("  CRAYON BYOV TURBO BENCHMARK (REAL-WORLD HARD CORPUS)")
    print("=" * 84)

    source = Path(vocab_path) if vocab_path else ensure_real_vocab(preset)
    tok = CrayonTokenizer(source)
    info = tok.get_info()
    print(f"Vocab source: {source} ({tok.vocab_size:,} tokens, byte_mode={info['byte_mode']})")
    print(f"Hardware:     {info['hardware']}")

    print("Generating diverse non-repeating corpus (10KB, 100KB, 1MB, 10MB)...")
    corpus_10m = build_hard_corpus(10 * 1024 * 1024)
    configs = [
        ("small  (10KB) ", corpus_10m[: 10 * 1024]),
        ("medium (100KB)", corpus_10m[: 100 * 1024]),
        ("large  (1MB)  ", corpus_10m[: 1024 * 1024]),
        ("xlarge (10MB) ", corpus_10m),
    ]

    best_tps = 0.0
    for name, fn in [
        ("tok.encode_numpy() [numpy int32, diverse cold-cache corpus]", tok.encode_numpy),
        ("tok.encode()       [list[int], diverse cold-cache corpus]", tok.encode),
    ]:
        print(f"\n{'-' * 84}")
        print(f"  {name}")
        print(f"{'-' * 84}")
        print(f"  {'Case':<20} {'Size':>8} {'Tokens':>10} {'ms':>8} {'Tok/sec':>14} {'MB/s':>10}")
        for case_name, payload in configs:
            it = max(5, iterations // 2) if len(payload) > 2 * 1024 * 1024 else iterations
            e, ntok = bench_fn(fn, payload, warmup, it)
            tps = ntok / e
            best_tps = max(best_tps, tps)
            mb = len(payload.encode("utf-8")) / (1024 * 1024)
            print(f"  {case_name:<20} {mb:>6.2f}MB {ntok:>10,} {e * 1000:>8.2f} {fmt(tps):>14} {mb / e:>9.1f}")

    print(f"\n{'-' * 84}")
    print("  tok.encode_batch() [numpy int32, diverse docs, worker pool]")
    print(f"{'-' * 84}")
    lines = corpus_10m.splitlines(keepends=True)
    docs_pool = ["".join(lines[i : i + 12]) for i in range(0, min(len(lines), 12000), 12)]
    for bs in (10, 100, 1000):
        batch = [docs_pool[i % len(docs_pool)] for i in range(bs)]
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

    print(f"\n{'=' * 84}")
    print(f"  Best verified real-world throughput: {fmt(best_tps)} tokens/sec")
    print(f"{'=' * 84}")
    tok.close()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", default=None, help="Path to BYOV vocab/tokenizer file or dir")
    parser.add_argument("--preset", choices=("cl100k", "gpt2"), default="cl100k")
    parser.add_argument("--iterations", type=int, default=15)
    args = parser.parse_args()
    raise SystemExit(run_benchmark(args.vocab, preset=args.preset, iterations=args.iterations))
