# CRAYON Benchmark Progress (Pure AVX2)

## Hardware & Environment
- **CPU:** AMD EPYC 7713 64-Core Processor (`avx2`, `fma`, `sse4.2`, `bmi1`, `bmi2`; no `avx512`)
- **Container CPU Affinity:** 2 vCPUs (`sched_getaffinity: 2`, `Pool=2`)
- **Compiler:** GCC 11.4.0 (`-O3 -std=c11 -mavx2 -mfma -msse4.2 -mbmi -mbmi2 -Wall -Wextra`)

## Architectural Changes Completed
1. **Pure AVX2 Focus (Removed GPU & AVX-512 Bloat):**
   - Removed `gpu_engine_cuda.cu`, `rocm_engine.hip`, CUDA/ROCm build hooks in `setup.py`, and `cuda`/`rocm` backend branches in `src/crayon/`.
   - Removed all `HAVE_AVX512` / `-mavx512*` code paths in `crayon_turbo.c` and `setup.py`.
   - Enabled `-msse4.2 -mbmi -mbmi2` in `setup.py` so hardware `crc32di` and bit-manipulation instructions are active.
2. **AVX2 2-Way PhraseCache + Non-Word Caching + Zero-Copy Batch Views:**
   - Added 64-byte cache-line-aligned 2-way `PhraseCache` (`4096` sets x 2 ways, `_mm256_cmpeq_epi8` verification + `_mm256_storeu_si256` emit) with exact `cross_bit` boundary checks.
   - Added non-word run caching in `L1`/`L2` with exact `pair_bits` boundary guards.
   - Replaced per-document `PyArray_SimpleNew` + `memcpy` in `encode_batch` with a single `PyCapsule`-managed slab and zero-copy `PyArray_SimpleNewFromData` views.

## Head-to-Head Benchmark: CRAYON vs. GigaToken
Corpus: Non-repeating multi-domain `build_hard_corpus(10MB)` (`bench_turbo.py`).

### GPT-2 (`gpt2_tokenizer.json`, 50,257 tokens)
| Case | CRAYON (tok/s) | GigaToken (tok/s) | Ratio (CRAYON / GigaToken) |
|---|---:|---:|---:|
| 10KB | 116.90M | 115.99M | 1.01x |
| 100KB | 137.84M | 139.24M | 0.99x |
| 1MB | 90.10M | 139.75M | 0.64x |
| 10MB | 85.59M | 102.07M | 0.84x |
| batch=10 | 4.82M | 4.99M | 0.97x |
| batch=100 | 86.81M | 54.93M | 1.58x |
| batch=1000 | 77.59M | 100.03M | 0.78x |

### cl100k (`cl100k_base.tiktoken`, 99,557 tokens)
| Case | CRAYON (tok/s) | GigaToken (tok/s) | Ratio (CRAYON / GigaToken) |
|---|---:|---:|---:|
| 10KB | 65.52M | 58.32M | 1.12x |
| 100KB | 105.93M | 99.03M | 1.07x |
| 1MB | 70.04M | 97.26M | 0.72x |
| 10MB | 63.88M | 93.95M | 0.68x |
| batch=10 | 64.00M | 6.37M | 10.05x |
| batch=100 | 70.63M | 37.51M | 1.88x |
| batch=1000 | 57.52M | 66.58M | 0.86x |

## Correctness & Parity
- `pytest -v`: **19/19 passed**.
- 1MB `cl100k` exact token-count parity vs pure DAT: **326,355 == 326,355**.
- 20KB `cl100k` encode/decode roundtrip: **True**.

## Status Relative to Targets
- **10x GigaToken / 800M-1.20B+ tok/s:** Not yet achieved on this 2-vCPU container; currently ~0.64x-1.88x GigaToken (10.05x on `cl100k` `batch=10`). Microbenchmarks show pure AVX2 boundary scanning reaches 19.70 GB/s/core and 100%-L1-hit 4-wide unrolled lookup reaches 1.21 GB/s/core (245M seg/s), while L3-bound 3.5MB DAT misses on cold/diverse 1MB+ text cap single-core DAT throughput at ~47M tok/s.
