# CRAYON Overnight Evolution TODO

## Status Legend
- [ ] Pending
- [/] In Progress
- [x] Done

## Tasks

### 1. Purge Dead Weight & Enforce CODERULES.md
- [x] Delete obsolete root scripts, patch scripts, stale benchmark dumps, and internal vocab artifacts
- [x] Delete internal profile/corpus/training bloat (`src/crayon/resources/`, `profiles.py`, `resources.py`, `training.py`, `vocab_builder.py`, `adaptive/`, `concurrency/`, `memory/`, `unicode/`, legacy C files)
- [x] Remove noisy print/telemetry hooks from `CrayonTokenizer` (`CrayonVocab`) and C/C++ extensions
- [x] Eliminate redundant legacy `cpu_engine.cpp` / `crayon_cpu.py` / `crayon_cpu_fallback.py` in favor of unified `crayon_turbo` + clean `-Wall -Wextra` build
- [x] Add `crayon_compiler` to `setup.py` and optimize DAT compilation (`O(N^2)` -> `first_free` BFS cursor, 22.4 ms for 50k vocab)

### 2. BYOV (Bring-Your-Own-Vocabulary) Drop-In Architecture
- [x] Remove all `lite`/`standard` internal vocabulary references across codebase, demos, benchmarks, and tests
- [x] Support drop-in loading of HuggingFace `tokenizer.json`, `vocab.json`, OpenAI `.tiktoken`, `vocab.txt`, model directories, `.dat`, and Python `dict`/`list`
- [x] Support raw byte tokens and sparse/arbitrary token IDs in C++ DAT compiler & decoder (`ByteLevel`, `Metaspace`, `WordPiece`, `raw_bytes`)
- [x] Auto-cache compiled `.dat` by content hash for instant mmap reloads
- [x] Ensure developer setup is <= 5 lines (`CrayonTokenizer.from_pretrained(...)` -> `encode`/`decode`)

### 3. Hyper-Focus Performance Optimization
- [x] Fix `crayon_turbo.c` longest-match parity with space-prefixed tokens, cross-boundary contractions (`g_cross_after_word` + `g_has_space_prefix`), exact bigram-guarded parallel chunk boundaries (`pair_bits` + `split_safe` + single-thread fallback for un-splittable spans), and independent per-instance `TurboEngine` state (`crayon_turbo.Engine`) with mutex-safe pool dispatch, verified 100% against reference greedy longest-match oracle
- [x] Fix thread scaling (`sched_getaffinity` CPU detection + dedicated per-worker `sem_t` + `SeqCst` spin/sleep protocol replacing broken shared condvar & 16-thread OpenMP cap) and contiguous slab batch allocation (`JOB_BATCH_TOK`) + 64KB stack fast path (`STACK_TOK_CAP=16384`)
- [x] Implement 64-byte AVX2/AVX-512 block bitmask scanner, branchless `M16` masking + SSE4.2 CRC32 hashing, 32KB L1d-resident word cache + 2MB 2-way L2 word cache, interleaved 16-byte `DATNode` layout, 2-byte `Root2` direct prefix table, 16-bit per-node `nwc_mask` cross-boundary filter, `g_fast_sep_lut`, and zero-check pre-sized output buffers
- [x] Benchmark honestly on this container (AMD EPYC 7713, pinned to **1 physical core / 2 SMT threads**, AVX2, no GPU/AVX-512) using a **real-world diverse cold-cache corpus** (code, JSON, technical prose, numbers, Unicode/emoji) and **real external BYOV vocabularies**:
  - `cl100k_base.tiktoken` (99,557 tokens): `tok.encode_numpy()` **88.10M tok/s** (10 KB), **73.10M tok/s** (100 KB), **73.14M tok/s** (1 MB, 223.4 MB/s), **69.44M tok/s** (10 MB); `tok.encode()` **68.00M** (10 KB) / **59.87M** (1 MB); `tok.encode_batch()` **89.86M** (`batch=10`), **64.14M** (`batch=100`), **61.67M tok/s** (`batch=1000`)
  - `gpt2/tokenizer.json` (50,257 tokens): `tok.encode_numpy()` **117.83M tok/s** (10 KB), **103.45M tok/s** (100 KB), **102.15M tok/s** (1 MB, 220.4 MB/s), **94.76M tok/s** (10 MB); `tok.encode()` **88.48M** (10 KB) / **76.09M** (1 MB); `tok.encode_batch()` **109.08M** (`batch=10`), **87.30M** (`batch=100`), **86.95M tok/s** (`batch=1000`)
  - Hardware note: AVX2 single-container ceiling here is bounded by 1 physical core (2 SMT threads); multi-core AVX2 (>=800M–1.20B+ tok/s), AVX-512, and GPU targets (H100/H200/MI300X/B200) require hardware not present in this environment

### 4. vLLM & SGLang Drop-In Compatibility
- [x] Implement HF `PreTrainedTokenizerFast` / vLLM `TokenizerBase` (`TokenizerLike`) / SGLang `get_tokenizer` duck-typed protocol (`encode`, `decode`, `tokenize`, `__call__`, `encode_plus`, `batch_encode_plus`, `batch_decode`, `convert_ids_to_tokens`, `convert_tokens_to_ids`, `convert_tokens_to_string`, `get_vocab`, `get_added_vocab`, `vocab_size`, `is_fast`, special tokens, `apply_chat_template`, `from_pretrained`, `save_pretrained`, `BatchEncoding`)
- [x] Write comprehensive tests verifying BYOV, longest-match parity (including punctuation/adversarial parallel splits), multi-instance/thread safety, and vLLM/SGLang/HF protocol compliance

### 5. Final Verification & Git Push
- [x] Run full test suite (`pytest -v`: 19/19 passed) and `bench_turbo.py` after final edit
- [x] Update `TODO.md` with exact verified results
- [x] Commit and push cleanly to `feat/overnight-run` (NEVER push to `main`)
