# CRAYON 🖍️

**High-Throughput Bring-Your-Own-Vocabulary (BYOV) Tokenizer Engine**

CRAYON is a zero-bloat, hardware-accelerated Double-Array Trie (DAT) tokenizer engine with drop-in support for external vocabularies and seamless compatibility with **Hugging Face `transformers`**, **vLLM**, and **SGLang**.

---

## Quick Start (<= 5 Lines)

```python
from crayon import CrayonTokenizer

tok = CrayonTokenizer.from_pretrained("path/to/model_or_tokenizer.json")
ids = tok.encode("Hello, world!")
text = tok.decode(ids)
```

Also works directly with `vocab.json`, `.tiktoken`, `vocab.txt`, `.dat`, Python `dict`, or `list`:

```python
from crayon import CrayonTokenizer

tok = CrayonTokenizer("path/to/cl100k_base.tiktoken")
arr = tok.encode_numpy("Tokenization at native C/SIMD speed.")
```

---

## Supported BYOV Formats

| Format | Notes |
| --- | --- |
| Hugging Face `tokenizer.json` / model dir | Extracts `model.vocab`, `added_tokens`, `ByteLevel` / `Metaspace` / `WordPiece`, and `tokenizer_config.json` metadata (`bos_token`, `eos_token`, `chat_template`, `model_max_length`) |
| `vocab.json` | `{token: id}` mapping or `[token, ...]` list |
| OpenAI `.tiktoken` | Base64 raw-byte tokens and ranks |
| `vocab.txt` | Line-delimited token list |
| `.dat` (+ optional `.json`) | Pre-compiled zero-copy memory-mapped DAT |
| Python `dict` / `list` | In-memory `str` or raw `bytes` vocabularies |

Compiled `.dat` binaries are cached automatically under `~/.cache/xerv/crayon/` (configurable via `CRAYON_CACHE_DIR`) for instant zero-copy `mmap` reloads.

---

## vLLM & SGLang Compatibility

`CrayonTokenizer` (also aliased as `CrayonVocab`) implements the duck-typed `PreTrainedTokenizerFast` / vLLM `TokenizerLike` / SGLang `get_tokenizer` interface:

- `is_fast = True`, `vocab_size`, `__len__`, `__contains__`, `get_vocab()`, `get_added_vocab()`
- `from_pretrained()`, `save_pretrained()`, `save_dat()`
- `encode()`, `encode_plus()`, `batch_encode_plus()`, `__call__()` returning `BatchEncoding` (with `.input_ids`, `.attention_mask`, `.token_type_ids`, `.tokens()`, `return_tensors="np" | "pt"`)
- `tokenize()` returning `list[str]`
- `decode()`, `batch_decode()`, `convert_tokens_to_ids()`, `convert_ids_to_tokens()`, `convert_tokens_to_string()`
- `bos_token`, `eos_token`, `unk_token`, `pad_token`, `sep_token`, `cls_token`, `mask_token` and `*_token_id`
- `all_special_tokens`, `all_special_tokens_extended`, `all_special_ids`, `special_tokens_map`
- `apply_chat_template()` (uses Jinja2 when installed, plus built-in ChatML fallback)

---

## Architecture

- **`src/crayon/c_ext/compiler.cpp`**: C++17 $O(N)$ BFS Double-Array Trie compiler supporting UTF-8 strings, arbitrary raw `bytes`, and sparse token IDs (`compile_dat`, `compile_dat_bytes`).
- **`src/crayon/c_ext/crayon_turbo.c`**: C11 SIMD tokenizer (`AVX2` / `AVX-512` 64-byte word-boundary bitmask scanner, hardware CRC32C word hashing, L1d-resident word cache + 2-way L2 word cache, space-prefixed word fusion, pre-sized output buffers, and a CPU-affinity-aware persistent worker pool).
- **`src/crayon/c_ext/gpu_engine_cuda.cu` & `rocm_engine.hip`**: Optional NVIDIA CUDA and AMD ROCm/HIP batch backends.
- **`src/crayon/compiler.py`, `hf_compat.py`, `tokenizer.py`**: Clean BYOV loader, HF/vLLM/SGLang protocol layer, and unified API.

---

## Build, Test & Benchmark

```bash
python3 setup.py build_ext --inplace
python3 -m pip install --no-build-isolation --no-deps -e .
python3 -m pytest -v
python3 bench_turbo.py
```

### Verified Local Measurements

Measured on an **AMD EPYC 7713** container constrained to **1 physical core / 2 SMT threads** (`sched_getaffinity` = `{75, 203}`, AVX2, no GPU/AVX-512 present in environment) using a **diverse, non-repeating cold-cache corpus** (repository C/C++/Python code, structured JSON logs, technical prose, numbers, and Unicode/emoji) with real external BYOV vocabularies:

- **`cl100k_base.tiktoken` (99,557 tokens)**:
  - `tok.encode_numpy()`: **88.10M tok/s** (10 KB), **73.10M tok/s** (100 KB), **73.14M tok/s** (**223.4 MB/s**, 1 MB), **69.44M tok/s** (**212.3 MB/s**, 10 MB).
  - `tok.encode()`: **68.00M tok/s** (10 KB), **61.39M tok/s** (100 KB), **59.87M tok/s** (1 MB), **50.80M tok/s** (10 MB).
  - `tok.encode_batch()`: **89.86M tok/s** (`batch=10`), **64.14M tok/s** (`batch=100`), **61.67M tok/s** (`batch=1000`).
- **`gpt2/tokenizer.json` (50,257 tokens)**:
  - `tok.encode_numpy()`: **117.83M tok/s** (10 KB), **103.45M tok/s** (100 KB), **102.15M tok/s** (**220.4 MB/s**, 1 MB), **94.76M tok/s** (**204.8 MB/s**, 10 MB).
  - `tok.encode()`: **88.48M tok/s** (10 KB), **82.17M tok/s** (100 KB), **76.09M tok/s** (1 MB), **50.15M tok/s** (10 MB).
  - `tok.encode_batch()`: **109.08M tok/s** (`batch=10`), **87.30M tok/s** (`batch=100`), **86.95M tok/s** (`batch=1000`).

Note: Multi-core host targets (800M–1.20B+ tokens/sec AVX2), AVX-512, and GPU targets (H100/H200/MI300X/B200) require hardware not exposed inside this 1-core/no-GPU container.
