"""Bring-Your-Own-Vocabulary (BYOV) loader and DAT compiler for CRAYON."""

from __future__ import annotations

import base64
import hashlib
import json
import mmap
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from .c_ext import get_compiler_backend

DEFAULT_MAX_LENGTH = 1_000_000_000_000_000_000


@lru_cache(maxsize=1)
def _gpt2_byte_maps() -> Tuple[Dict[int, str], Dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


def _bytelevel_token_to_bytes(token: str) -> bytes:
    _, u2b = _gpt2_byte_maps()
    out = bytearray()
    for ch in token:
        b = u2b.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


def _extract_special_str(val: Any) -> Optional[str]:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        return val.get("content")
    return None


def _detect_byte_mode(hf_data: Dict[str, Any], vocab: Dict[str, int]) -> str:
    for section in ("pre_tokenizer", "decoder"):
        block = hf_data.get(section)
        if not isinstance(block, dict):
            continue
        blob = json.dumps(block)
        if '"ByteLevel"' in blob:
            return "byte_level"
        if '"Metaspace"' in blob:
            return "metaspace"
        if '"WordPiece"' in blob:
            return "wordpiece"
    sample = list(vocab.keys())[:2000]
    if any("Ġ" in t or "Ċ" in t for t in sample):
        return "byte_level"
    if any("▁" in t for t in sample):
        return "metaspace"
    if any(t.startswith("##") and len(t) > 2 for t in sample):
        return "wordpiece"
    return "none"


@dataclass(slots=True)
class LoadedVocabulary:
    id_to_token: List[str]
    token_to_id: Dict[str, int]
    dat_buffer: Union[bytes, mmap.mmap]
    added_tokens_encoder: Dict[str, int] = field(default_factory=dict)
    added_tokens_decoder: Dict[int, str] = field(default_factory=dict)
    special_tokens_map: Dict[str, str] = field(default_factory=dict)
    special_ids: Set[int] = field(default_factory=set)
    unk_token_id: int = 1
    byte_mode: str = "none"
    chat_template: Optional[str] = None
    model_max_length: int = DEFAULT_MAX_LENGTH
    add_bos_token: bool = False
    add_eos_token: bool = False
    name_or_path: str = ""
    raw_bytes_tokens: Optional[Dict[int, bytes]] = None
    _file_ref: Optional[Any] = None

    def close(self) -> None:
        if isinstance(self.dat_buffer, mmap.mmap):
            try:
                self.dat_buffer.close()
            except Exception:
                pass
        if self._file_ref is not None:
            try:
                self._file_ref.close()
            except Exception:
                pass
            self._file_ref = None


def _cache_dir() -> Path:
    base = os.environ.get("CRAYON_CACHE_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "xerv", "crayon")
    return Path(base)


def _compile_or_load_cached(
    entries: Union[List[Union[str, bytes, None]], Dict[Union[str, bytes], int]],
    cache_key: Optional[str],
    use_cache: bool,
) -> Tuple[Union[bytes, mmap.mmap], Optional[Any]]:
    compiler = get_compiler_backend()
    if compiler is None:
        raise ImportError("crayon_compiler native extension is required")

    if use_cache and cache_key:
        try:
            cdir = _cache_dir()
            cdir.mkdir(parents=True, exist_ok=True)
            dat_path = cdir / f"{cache_key}.dat"
            if not dat_path.exists():
                tmp_path = cdir / f"{cache_key}.{os.getpid()}.tmp"
                compiler.compile_dat(entries, str(tmp_path))
                os.replace(tmp_path, dat_path)
            fh = open(dat_path, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            return mm, fh
        except OSError:
            pass

    return compiler.compile_dat_bytes(entries), None


def _build_id_to_token(token_to_id: Dict[str, int]) -> List[str]:
    if not token_to_id:
        return []
    max_id = max(token_to_id.values())
    table = [""] * (max_id + 1)
    for tok, tid in token_to_id.items():
        if 0 <= tid <= max_id:
            table[tid] = tok
    return table


def _infer_unk_id(token_to_id: Dict[str, int], special_map: Optional[Dict[str, str]] = None) -> int:
    if special_map and "unk_token" in special_map and special_map["unk_token"] in token_to_id:
        return token_to_id[special_map["unk_token"]]
    for cand in ("<unk>", "<UNK>", "[UNK]"):
        if cand in token_to_id:
            return token_to_id[cand]
    return 1


def _read_tokenizer_config(
    directory: Path, special_map: Dict[str, str]
) -> Tuple[Optional[str], int, bool, bool, Optional[str]]:
    cfg_path = directory / "tokenizer_config.json"
    chat_template = None
    max_len = DEFAULT_MAX_LENGTH
    add_bos = False
    add_eos = False
    byte_mode: Optional[str] = None
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for key in ("bos_token", "eos_token", "unk_token", "pad_token", "sep_token", "cls_token", "mask_token"):
                if key not in special_map and key in cfg:
                    s = _extract_special_str(cfg[key])
                    if s:
                        special_map[key] = s
            if isinstance(cfg.get("chat_template"), str):
                chat_template = cfg["chat_template"]
            elif isinstance(cfg.get("chat_template"), list) and cfg["chat_template"]:
                first = cfg["chat_template"][0]
                if isinstance(first, dict) and isinstance(first.get("template"), str):
                    chat_template = first["template"]
            ml = cfg.get("model_max_length")
            if isinstance(ml, int) and ml > 0:
                max_len = ml
            add_bos = bool(cfg.get("add_bos_token", False))
            add_eos = bool(cfg.get("add_eos_token", False))
            if isinstance(cfg.get("byte_mode"), str):
                byte_mode = cfg["byte_mode"]
        except Exception:
            pass
    return chat_template, max_len, add_bos, add_eos, byte_mode


def _file_cache_key(path: Path, extra: str = "") -> str:
    st = path.stat()
    raw = f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}:{extra}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _load_hf_tokenizer_json(path: Path, use_cache: bool) -> LoadedVocabulary:
    data = json.loads(path.read_text(encoding="utf-8"))
    model = data.get("model", {})
    raw_vocab = model.get("vocab", {})

    token_to_id: Dict[str, int] = {}
    if isinstance(raw_vocab, dict):
        for k, v in raw_vocab.items():
            token_to_id[str(k)] = int(v)
    elif isinstance(raw_vocab, list):
        # Unigram model format: [[token, score], ...]
        for idx, item in enumerate(raw_vocab):
            tok = item[0] if isinstance(item, list) else str(item)
            token_to_id[str(tok)] = idx

    added_enc: Dict[str, int] = {}
    added_dec: Dict[int, str] = {}
    special_ids: Set[int] = set()
    for entry in data.get("added_tokens", []):
        content = entry.get("content")
        tid = entry.get("id")
        if content is None or tid is None:
            continue
        tid = int(tid)
        token_to_id[content] = tid
        added_enc[content] = tid
        added_dec[tid] = content
        if entry.get("special", False):
            special_ids.add(tid)

    byte_mode = _detect_byte_mode(data, token_to_id)
    special_map: Dict[str, str] = {}
    unk_tok = model.get("unk_token")
    if isinstance(unk_tok, str):
        special_map["unk_token"] = unk_tok

    chat_template, max_len, add_bos, add_eos, _ = _read_tokenizer_config(path.parent, special_map)
    for sp_tok in special_map.values():
        if sp_tok in token_to_id:
            special_ids.add(token_to_id[sp_tok])

    unk_id = _infer_unk_id(token_to_id, special_map)

    compile_entries: Dict[bytes, int] = {}
    for tok, tid in sorted(token_to_id.items(), key=lambda kv: kv[1]):
        if tid in added_dec:
            b = tok.encode("utf-8")
        elif byte_mode == "byte_level":
            b = _bytelevel_token_to_bytes(tok)
        elif byte_mode == "metaspace":
            b = tok.replace("▁", " ").encode("utf-8")
        else:
            b = tok.encode("utf-8")
        if b and b not in compile_entries:
            compile_entries[b] = tid

    dat_buf, fh = _compile_or_load_cached(compile_entries, _file_cache_key(path, byte_mode), use_cache)
    return LoadedVocabulary(
        id_to_token=_build_id_to_token(token_to_id),
        token_to_id=token_to_id,
        dat_buffer=dat_buf,
        added_tokens_encoder=added_enc,
        added_tokens_decoder=added_dec,
        special_tokens_map=special_map,
        special_ids=special_ids,
        unk_token_id=unk_id,
        byte_mode=byte_mode,
        chat_template=chat_template,
        model_max_length=max_len,
        add_bos_token=add_bos,
        add_eos_token=add_eos,
        name_or_path=str(path.parent if path.name == "tokenizer.json" else path),
        _file_ref=fh,
    )


def _load_vocab_json(path: Path, use_cache: bool) -> LoadedVocabulary:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(loaded, dict) and "model" in loaded:
        return _load_hf_tokenizer_json(path, use_cache)

    if isinstance(loaded, dict) and "vocab" in loaded and isinstance(loaded["vocab"], dict):
        raw_map = loaded["vocab"]
    elif isinstance(loaded, dict):
        raw_map = loaded
    elif isinstance(loaded, list):
        raw_map = {str(tok): idx for idx, tok in enumerate(loaded)}
    else:
        raise ValueError(f"Unsupported JSON vocabulary format in {path}")

    token_to_id = {str(k): int(v) for k, v in raw_map.items()}
    special_map: Dict[str, str] = {}
    chat_template, max_len, add_bos, add_eos, cfg_byte_mode = _read_tokenizer_config(path.parent, special_map)
    byte_mode = cfg_byte_mode or _detect_byte_mode({}, token_to_id)
    special_ids = {token_to_id[t] for t in special_map.values() if t in token_to_id}
    unk_id = _infer_unk_id(token_to_id, special_map)

    compile_entries: Dict[bytes, int] = {}
    for tok, tid in sorted(token_to_id.items(), key=lambda kv: kv[1]):
        if tid in special_ids:
            b = tok.encode("utf-8")
        elif byte_mode == "byte_level":
            b = _bytelevel_token_to_bytes(tok)
        elif byte_mode == "metaspace":
            b = tok.replace("▁", " ").encode("utf-8")
        else:
            b = tok.encode("utf-8")
        if b and b not in compile_entries:
            compile_entries[b] = tid

    dat_buf, fh = _compile_or_load_cached(compile_entries, _file_cache_key(path, byte_mode), use_cache)
    return LoadedVocabulary(
        id_to_token=_build_id_to_token(token_to_id),
        token_to_id=token_to_id,
        dat_buffer=dat_buf,
        special_tokens_map=special_map,
        special_ids=special_ids,
        unk_token_id=unk_id,
        byte_mode=byte_mode,
        chat_template=chat_template,
        model_max_length=max_len,
        add_bos_token=add_bos,
        add_eos_token=add_eos,
        name_or_path=str(path),
        _file_ref=fh,
    )


def _load_tiktoken(path: Path, use_cache: bool) -> LoadedVocabulary:
    raw_bytes_tokens: Dict[int, bytes] = {}
    token_to_id: Dict[str, int] = {}
    compile_entries: Dict[bytes, int] = {}

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            b64_part, rank_part = line.split()
            b = base64.b64decode(b64_part)
            tid = int(rank_part)
            raw_bytes_tokens[tid] = b
            s = b.decode("utf-8", errors="replace")
            token_to_id[s] = tid
            if b:
                compile_entries[b] = tid

    dat_buf, file_ref = _compile_or_load_cached(compile_entries, _file_cache_key(path, "tiktoken"), use_cache)
    return LoadedVocabulary(
        id_to_token=_build_id_to_token(token_to_id),
        token_to_id=token_to_id,
        dat_buffer=dat_buf,
        raw_bytes_tokens=raw_bytes_tokens,
        unk_token_id=0,
        byte_mode="raw_bytes",
        name_or_path=str(path),
        _file_ref=file_ref,
    )


def _load_vocab_txt(path: Path, use_cache: bool) -> LoadedVocabulary:
    tokens = [line.rstrip("\r\n") for line in path.read_text(encoding="utf-8").splitlines() if line.rstrip("\r\n")]
    token_to_id = {tok: i for i, tok in enumerate(tokens)}
    special_map: Dict[str, str] = {}
    chat_template, max_len, add_bos, add_eos, cfg_byte_mode = _read_tokenizer_config(path.parent, special_map)
    for cand_key, cand_tok in (("unk_token", "[UNK]"), ("cls_token", "[CLS]"), ("sep_token", "[SEP]"), ("pad_token", "[PAD]"), ("mask_token", "[MASK]")):
        if cand_tok in token_to_id and cand_key not in special_map:
            special_map[cand_key] = cand_tok
    special_ids = {token_to_id[t] for t in special_map.values() if t in token_to_id}
    unk_id = _infer_unk_id(token_to_id, special_map)
    byte_mode = cfg_byte_mode or ("wordpiece" if any(t.startswith("##") and len(t) > 2 for t in tokens[:2000]) else "none")
    dat_buf, fh = _compile_or_load_cached(tokens, _file_cache_key(path, "txt"), use_cache)
    return LoadedVocabulary(
        id_to_token=tokens,
        token_to_id=token_to_id,
        dat_buffer=dat_buf,
        special_tokens_map=special_map,
        special_ids=special_ids,
        unk_token_id=unk_id,
        byte_mode=byte_mode,
        chat_template=chat_template,
        model_max_length=max_len,
        add_bos_token=add_bos,
        add_eos_token=add_eos,
        name_or_path=str(path),
        _file_ref=fh,
    )


def _load_dat_file(path: Path) -> LoadedVocabulary:
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    id_to_token: List[str] = []
    token_to_id: Dict[str, int] = {}
    json_sidecar = path.with_suffix(".json")
    if json_sidecar.is_file():
        loaded = json.loads(json_sidecar.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            id_to_token = [str(t) for t in loaded]
            token_to_id = {t: i for i, t in enumerate(id_to_token)}
        elif isinstance(loaded, dict) and "vocab" in loaded:
            token_to_id = {str(k): int(v) for k, v in loaded["vocab"].items()}
            id_to_token = _build_id_to_token(token_to_id)
        elif isinstance(loaded, dict):
            token_to_id = {str(k): int(v) for k, v in loaded.items()}
            id_to_token = _build_id_to_token(token_to_id)

    return LoadedVocabulary(
        id_to_token=id_to_token,
        token_to_id=token_to_id,
        dat_buffer=mm,
        unk_token_id=_infer_unk_id(token_to_id),
        name_or_path=str(path),
        _file_ref=fh,
    )


def _resolve_directory(directory: Path) -> Path:
    for name in ("tokenizer.json", "vocab.json", "vocab.txt"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    for ext in ("*.tiktoken", "*.dat"):
        matches = sorted(directory.glob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No supported vocabulary file found in {directory}")


def _maybe_download_hf_repo(repo_id: str, **kwargs: Any) -> Optional[Path]:
    try:
        from huggingface_hub import snapshot_download
        local_dir = snapshot_download(
            repo_id,
            allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "vocab.txt", "*.tiktoken"],
            **{k: v for k, v in kwargs.items() if k in ("revision", "token", "cache_dir", "local_files_only")},
        )
        return Path(local_dir)
    except Exception:
        return None


def load_byov(
    source: Union[str, os.PathLike, Sequence[Union[str, bytes]], Dict[Union[str, bytes], int]],
    *,
    use_cache: bool = True,
    **kwargs: Any,
) -> LoadedVocabulary:
    """Load any user-supplied vocabulary artifact or in-memory mapping into DAT form."""
    if isinstance(source, (str, os.PathLike)):
        path = Path(os.path.expanduser(str(source)))
        if not path.exists() and isinstance(source, str) and "/" in source:
            dl = _maybe_download_hf_repo(source, **kwargs)
            if dl is not None:
                path = dl
        if not path.exists():
            raise FileNotFoundError(f"Vocabulary path not found: {source}")
        if path.is_dir():
            path = _resolve_directory(path)

        suffix = path.suffix.lower()
        if suffix == ".dat":
            return _load_dat_file(path)
        if suffix == ".tiktoken":
            return _load_tiktoken(path, use_cache)
        if suffix == ".txt":
            return _load_vocab_txt(path, use_cache)
        if path.name == "tokenizer.json":
            return _load_hf_tokenizer_json(path, use_cache)
        if suffix == ".json":
            return _load_vocab_json(path, use_cache)
        raise ValueError(f"Unsupported vocabulary file extension: {path.suffix}")

    if isinstance(source, dict):
        raw_bytes_tokens: Optional[Dict[int, bytes]] = None
        token_to_id: Dict[str, int] = {}
        for k, v in source.items():
            tid = int(v)
            if isinstance(k, bytes):
                if raw_bytes_tokens is None:
                    raw_bytes_tokens = {}
                raw_bytes_tokens[tid] = k
                token_to_id[k.decode("utf-8", errors="replace")] = tid
            else:
                token_to_id[str(k)] = tid
        dat_buf, fh = _compile_or_load_cached(source, None, False)
        return LoadedVocabulary(
            id_to_token=_build_id_to_token(token_to_id),
            token_to_id=token_to_id,
            dat_buffer=dat_buf,
            unk_token_id=_infer_unk_id(token_to_id),
            raw_bytes_tokens=raw_bytes_tokens,
            byte_mode="raw_bytes" if raw_bytes_tokens else "none",
            _file_ref=fh,
        )

    if isinstance(source, (list, tuple)):
        entries = list(source)
        raw_bytes_tokens = None
        id_to_token: List[str] = []
        token_to_id = {}
        for i, item in enumerate(entries):
            if isinstance(item, bytes):
                if raw_bytes_tokens is None:
                    raw_bytes_tokens = {}
                raw_bytes_tokens[i] = item
                s = item.decode("utf-8", errors="replace")
            else:
                s = "" if item is None else str(item)
            id_to_token.append(s)
            if s:
                token_to_id[s] = i
        dat_buf, fh = _compile_or_load_cached(entries, None, False)
        return LoadedVocabulary(
            id_to_token=id_to_token,
            token_to_id=token_to_id,
            dat_buffer=dat_buf,
            unk_token_id=_infer_unk_id(token_to_id),
            raw_bytes_tokens=raw_bytes_tokens,
            byte_mode="raw_bytes" if raw_bytes_tokens else "none",
            _file_ref=fh,
        )

    raise TypeError(f"Unsupported vocabulary source type: {type(source).__name__}")
