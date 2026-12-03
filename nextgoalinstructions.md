# CRAYON EVOLUTION MISSION: BEAT GIGATOKEN BY 10x ON AVX2 (PURE AVX2, NO EXCUSES)

## TARGETS (MUST BE ACHIEVED — NO EXCUSES)
1. **Primary Competitive Target:** Beat **GigaToken** (`import gigatoken`, already installed on this machine) by **>= 10x** across ALL cold-cache, non-repeating real-world benchmarks (`gpt2` and `cl100k`, 10KB / 100KB / 1MB / 10MB, and `encode_batch` for batch=10 / 100 / 1000).
2. **Primary AVX2 Target:** **800M to 1.20B+ tokens/sec** on AVX2 (256-bit SIMD, 32 Bytes/cycle).
3. **No Excuses Rule:** Do NOT stop and say "single-core container limits prevent hitting the target" or "all tasks are complete" until **10x GigaToken** and the **AVX2 target** are genuinely achieved and verified in head-to-head benchmarks on this machine. Keep innovating, profiling, and evolving relentlessly.

## MANDATORY ARCHITECTURAL SCOPE
1. **AVX2-ONLY FOCUS (Remove GPU & AVX-512 Bloat):**
   - Remove CUDA (`gpu_engine_cuda.cu`), ROCm (`rocm_engine.hip`), and AVX-512 code paths, build hooks, and device branches. Focus 100% on **pure AVX2 + C11/C++17**.
   - Keep `CODERULES.md` strictly enforced: zero `TODO`/placeholders, zero compiler warnings (`-Wall -Wextra`), untested code is rejected, minimal moving parts, self-documenting clarity.
2. **Deep Research & Web Search:**
   - Actively use web search (`search_web`) to study modern ultra-fast tokenization architectures (`gigatoken`, `tiktoken`, `kitoken`, SIMD pretokenization, multi-token word-sequence caches, compressed DFA/trie layouts, minimal-perfect hashing, cache-line-aligned flat tables, zero-copy NumPy output).
3. **Maintain Existing Requirements:**
   - Pure **BYOV (Bring-Your-Own-Vocabulary)** drop-in architecture (`tokenizer.json`, `vocab.json`, `.tiktoken`, `vocab.txt`, `.dat`, `dict`/`list`), zero internal vocabularies (`lite`/`standard`).
   - Developer setup **<= 5 lines** (`CrayonTokenizer("path") -> encode/decode`).
   - Full **vLLM, SGLang, and Hugging Face** `PreTrainedTokenizerFast` / `TokenizerBase` duck-typed compatibility.
   - All `pytest` unit tests + exact tokenization parity must continue to pass 100%.

## MANDATORY HYPER-HONEST BENCHMARK BAR
- Never repeat a tiny 480-byte paragraph or use dummy `tok0..tokN` filler.
- Always benchmark **CRAYON vs. GigaToken head-to-head** on the exact same non-repeating, cold-cache, multi-domain corpus (`gpt2_tokenizer.json` and `cl100k_base.tiktoken`) and report the exact `tokens/sec`, `MB/s`, and `CRAYON / GigaToken` speedup ratio honestly.
- Never inflate scores, never fake numbers, never skip correctness parity checks.
- Track exact verified progress in `BENCHMARK_PROGRESS.md` (not `TODO.md` marked "done") and commit & push every verified improvement to `feat/overnight-run` (NEVER push to `main`).
