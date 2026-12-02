"""Unified BYOV CRAYON Tokenizer with HF PreTrainedTokenizerFast / vLLM / SGLang compatibility."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from .c_ext import get_turbo_backend, is_cuda_available, is_rocm_available
from .compiler import (
    DEFAULT_MAX_LENGTH,
    LoadedVocabulary,
    _bytelevel_token_to_bytes,
    load_byov,
)
from .hf_compat import (
    BatchEncoding,
    apply_truncation,
    convert_tensors,
    pad_sequences,
    render_chat_template,
)


class CrayonTokenizer:
    """High-throughput Bring-Your-Own-Vocabulary tokenizer compatible with HF, vLLM, and SGLang."""

    is_fast: bool = True

    def __init__(
        self,
        vocab: Optional[
            Union[str, os.PathLike, Sequence[Union[str, bytes]], Dict[Union[str, bytes], int]]
        ] = None,
        *,
        device: str = "auto",
        use_cache: bool = True,
        unk_token: Optional[str] = None,
        bos_token: Optional[str] = None,
        eos_token: Optional[str] = None,
        pad_token: Optional[str] = None,
        sep_token: Optional[str] = None,
        cls_token: Optional[str] = None,
        mask_token: Optional[str] = None,
        model_max_length: Optional[int] = None,
        padding_side: str = "right",
        truncation_side: str = "right",
        chat_template: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if device not in ("auto", "cpu", "cuda", "rocm"):
            raise ValueError(f"Invalid device: {device!r}")

        self._lock = threading.RLock()
        turbo_mod = get_turbo_backend()
        if turbo_mod is None:
            raise ImportError("crayon_turbo native extension is not available")
        self._turbo = turbo_mod.Engine() if hasattr(turbo_mod, "Engine") else turbo_mod

        self._gpu_backend: Optional[Any] = None
        self._requested_device = device
        self.device = self._resolve_device(device)
        self._vocab_state: Optional[LoadedVocabulary] = None
        self._loaded = False

        self.name_or_path = ""
        self.model_max_length = model_max_length or DEFAULT_MAX_LENGTH
        self.padding_side = padding_side
        self.truncation_side = truncation_side
        self.chat_template = chat_template
        self.add_bos_token = False
        self.add_eos_token = False

        self._id_to_token: List[str] = []
        self._token_to_id: Dict[str, int] = {}
        self.added_tokens_encoder: Dict[str, int] = {}
        self.added_tokens_decoder: Dict[int, str] = {}
        self._special_ids: Set[int] = set()
        self._byte_mode = "none"
        self._raw_bytes_tokens: Optional[Dict[int, bytes]] = None

        self.unk_token: Optional[str] = unk_token
        self.bos_token: Optional[str] = bos_token
        self.eos_token: Optional[str] = eos_token
        self.pad_token: Optional[str] = pad_token
        self.sep_token: Optional[str] = sep_token
        self.cls_token: Optional[str] = cls_token
        self.mask_token: Optional[str] = mask_token
        self.additional_special_tokens: List[str] = []

        if vocab is not None:
            self.load(vocab, use_cache=use_cache, **kwargs)

        # Apply explicit constructor overrides after loading artifact metadata
        for attr, val in (
            ("unk_token", unk_token),
            ("bos_token", bos_token),
            ("eos_token", eos_token),
            ("pad_token", pad_token),
            ("sep_token", sep_token),
            ("cls_token", cls_token),
            ("mask_token", mask_token),
        ):
            if val is not None:
                setattr(self, attr, val)
        if model_max_length is not None:
            self.model_max_length = model_max_length
        if chat_template is not None:
            self.chat_template = chat_template

    def _resolve_device(self, requested: str) -> str:
        env = os.environ.get("CRAYON_DEVICE", "").strip().lower()
        if requested == "auto" and env in ("cpu", "cuda", "rocm"):
            requested = env
        if requested == "cuda" or (requested == "auto" and is_cuda_available()):
            try:
                from .c_ext import crayon_cuda
                _ = crayon_cuda.get_hardware_info()
                self._gpu_backend = crayon_cuda
                return "cuda"
            except Exception:
                pass
        if requested == "rocm" or (requested == "auto" and is_rocm_available()):
            try:
                from .c_ext import crayon_rocm
                _ = crayon_rocm.get_hardware_info()
                self._gpu_backend = crayon_rocm
                return "rocm"
            except Exception:
                pass
        self._gpu_backend = None
        return "cpu"

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike],
        *args: Any,
        **kwargs: Any,
    ) -> "CrayonTokenizer":
        return cls(pretrained_model_name_or_path, **kwargs)

    @classmethod
    def from_file(cls, path: Union[str, os.PathLike], **kwargs: Any) -> "CrayonTokenizer":
        return cls(path, **kwargs)

    def load(
        self,
        source: Union[str, os.PathLike, Sequence[Union[str, bytes]], Dict[Union[str, bytes], int]],
        *,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> "CrayonTokenizer":
        with self._lock:
            loaded = load_byov(source, use_cache=use_cache, **kwargs)

            if self._vocab_state is not None:
                self._vocab_state.close()

            self._turbo.load_dat(loaded.dat_buffer, loaded.unk_token_id)
            if self.device == "cuda" and self._gpu_backend is not None:
                self._gpu_backend.load_gpu(bytes(loaded.dat_buffer))
            elif self.device == "rocm" and self._gpu_backend is not None:
                self._gpu_backend.load_rocm(bytes(loaded.dat_buffer))

            self._vocab_state = loaded
            self._id_to_token = loaded.id_to_token
            self._token_to_id = loaded.token_to_id
            self.added_tokens_encoder = dict(loaded.added_tokens_encoder)
            self.added_tokens_decoder = dict(loaded.added_tokens_decoder)
            self._special_ids = set(loaded.special_ids)
            self._byte_mode = loaded.byte_mode
            self._raw_bytes_tokens = loaded.raw_bytes_tokens
            self.name_or_path = loaded.name_or_path
            if loaded.chat_template and not self.chat_template:
                self.chat_template = loaded.chat_template
            if loaded.model_max_length != DEFAULT_MAX_LENGTH:
                self.model_max_length = loaded.model_max_length
            self.add_bos_token = loaded.add_bos_token
            self.add_eos_token = loaded.add_eos_token

            for key in ("unk_token", "bos_token", "eos_token", "pad_token", "sep_token", "cls_token", "mask_token"):
                if getattr(self, key) is None and key in loaded.special_tokens_map:
                    setattr(self, key, loaded.special_tokens_map[key])

            self._loaded = True
            return self

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError("No vocabulary loaded. Pass a vocabulary path/dict/list or call load().")

    # ── Special Token Properties (HF / vLLM / SGLang) ────────────────────────

    def _token_id(self, tok: Optional[str]) -> Optional[int]:
        if tok is None:
            return None
        return self._token_to_id.get(tok)

    @property
    def unk_token_id(self) -> Optional[int]:
        tid = self._token_id(self.unk_token)
        if tid is not None:
            return tid
        return self._vocab_state.unk_token_id if self._vocab_state else 1

    @property
    def bos_token_id(self) -> Optional[int]:
        return self._token_id(self.bos_token)

    @property
    def eos_token_id(self) -> Optional[int]:
        return self._token_id(self.eos_token)

    @property
    def pad_token_id(self) -> Optional[int]:
        return self._token_id(self.pad_token)

    @property
    def sep_token_id(self) -> Optional[int]:
        return self._token_id(self.sep_token)

    @property
    def cls_token_id(self) -> Optional[int]:
        return self._token_id(self.cls_token)

    @property
    def mask_token_id(self) -> Optional[int]:
        return self._token_id(self.mask_token)

    @property
    def special_tokens_map(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k in ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"):
            v = getattr(self, k)
            if v is not None:
                out[k] = v
        if self.additional_special_tokens:
            out["additional_special_tokens"] = list(self.additional_special_tokens)
        return out

    @property
    def all_special_tokens(self) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for tok in (
            self.bos_token,
            self.eos_token,
            self.unk_token,
            self.sep_token,
            self.pad_token,
            self.cls_token,
            self.mask_token,
            *self.additional_special_tokens,
        ):
            if tok is not None and tok not in seen:
                seen.add(tok)
                out.append(tok)
        for tid in sorted(self._special_ids):
            if 0 <= tid < len(self._id_to_token):
                tok = self._id_to_token[tid]
                if tok and tok not in seen:
                    seen.add(tok)
                    out.append(tok)
        return out

    @property
    def all_special_tokens_extended(self) -> List[str]:
        return self.all_special_tokens

    @property
    def all_special_ids(self) -> List[int]:
        ids = set(self._special_ids)
        for tok in self.all_special_tokens:
            tid = self._token_to_id.get(tok)
            if tid is not None:
                ids.add(tid)
        return sorted(ids)

    @property
    def additional_special_tokens_ids(self) -> List[int]:
        return [self._token_to_id[t] for t in self.additional_special_tokens if t in self._token_to_id]

    @property
    def vocab_size(self) -> int:
        return len(self._token_to_id) if self._token_to_id else len(self._id_to_token)

    @property
    def id_to_token(self) -> List[str]:
        return self._id_to_token

    def __len__(self) -> int:
        return self.vocab_size

    def __contains__(self, token: str) -> bool:
        return token in self._token_to_id

    def get_vocab(self) -> Dict[str, int]:
        return dict(self._token_to_id)

    def get_added_vocab(self) -> Dict[str, int]:
        return dict(self.added_tokens_encoder)

    # ── Fast Encoding Entry Points ────────────────────────────────────────────

    def encode_numpy(self, text: str) -> np.ndarray:
        """Zero-overhead native path returning int32 NumPy array."""
        self._require_loaded()
        return self._turbo.tokenize(text)

    def encode_batch(self, texts: Sequence[str], *, as_numpy: bool = True) -> List[Any]:
        """Parallel C batch tokenization."""
        self._require_loaded()
        batch = list(texts)
        if as_numpy:
            return self._turbo.tokenize_batch(batch)
        return self._turbo.tokenize_batch_to_list(batch)

    def _encode_raw_list(self, text: str) -> List[int]:
        self._require_loaded()
        if self.device == "cuda" and self._gpu_backend is not None:
            ret = self._gpu_backend.tokenize_batch_gpu([text])
            res = ret[0] if isinstance(ret, tuple) else ret
            return list(res[0])
        if self.device == "rocm" and self._gpu_backend is not None:
            return list(self._gpu_backend.tokenize_batch_rocm([text])[0])
        return self._turbo.tokenize_to_list(text)

    def build_inputs_with_special_tokens(
        self, token_ids_0: List[int], token_ids_1: Optional[List[int]] = None
    ) -> List[int]:
        bos = [self.bos_token_id] if (self.add_bos_token and self.bos_token_id is not None) else []
        eos = [self.eos_token_id] if (self.add_eos_token and self.eos_token_id is not None) else []
        if token_ids_1 is None:
            return bos + token_ids_0 + eos
        sep = [self.sep_token_id] if self.sep_token_id is not None else eos
        return bos + token_ids_0 + sep + token_ids_1 + eos

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return len(self.build_inputs_with_special_tokens([], [] if pair else None))

    def _prepare_pair_ids(
        self,
        text: Union[str, List[int]],
        text_pair: Optional[Union[str, List[int]]],
        add_special_tokens: bool,
        truncation: Union[bool, str],
        max_length: Optional[int],
    ) -> Tuple[List[int], List[int], Optional[List[int]]]:
        ids0 = list(text) if isinstance(text, list) else self._encode_raw_list(text)
        ids1 = (
            None
            if text_pair is None
            else (list(text_pair) if isinstance(text_pair, list) else self._encode_raw_list(text_pair))
        )
        if ids1 is None and (
            not add_special_tokens
            or (
                not (self.add_bos_token and self.bos_token_id is not None)
                and not (self.add_eos_token and self.eos_token_id is not None)
            )
        ):
            ids = ids0
        else:
            ids = self.build_inputs_with_special_tokens(ids0, ids1) if add_special_tokens else (ids0 + (ids1 or []))
        eff_max = max_length if max_length is not None else self.model_max_length
        return apply_truncation(ids, eff_max, truncation, self.truncation_side), ids0, ids1

    def encode(
        self,
        text: Union[str, List[int]],
        text_pair: Optional[Union[str, List[int]]] = None,
        add_special_tokens: bool = True,
        padding: Union[bool, str] = False,
        truncation: Union[bool, str] = False,
        max_length: Optional[int] = None,
        return_tensors: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        if (
            text_pair is None
            and not padding
            and not truncation
            and not return_tensors
            and isinstance(text, str)
            and self.device == "cpu"
            and (not add_special_tokens or (not self.add_bos_token and not self.add_eos_token))
        ):
            self._require_loaded()
            return self._turbo.tokenize_to_list(text)

        ids, _, _ = self._prepare_pair_ids(text, text_pair, add_special_tokens, truncation, max_length)

        if padding:
            pad_id = self.pad_token_id if self.pad_token_id is not None else (self.eos_token_id or 0)
            padded = pad_sequences(
                [ids], None, padding=padding, max_length=max_length, pad_to_multiple_of=None,
                pad_token_id=pad_id, padding_side=self.padding_side, return_attention_mask=False,
            )
            ids = padded["input_ids"][0]

        if return_tensors == "np":
            return np.asarray([ids], dtype=np.int64)
        if return_tensors == "pt":
            return convert_tensors({"input_ids": [ids]}, "pt")["input_ids"]
        return ids

    def tokenize(self, text: str, **kwargs: Any) -> List[str]:
        """HF / vLLM TokenizerLike.tokenize(): return subword token strings."""
        ids = self._encode_raw_list(text)
        return self.convert_ids_to_tokens(ids)

    def encode_plus(
        self,
        text: Union[str, List[int]],
        text_pair: Optional[Union[str, List[int]]] = None,
        add_special_tokens: bool = True,
        padding: Union[bool, str] = False,
        truncation: Union[bool, str] = False,
        max_length: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
        return_tensors: Optional[str] = None,
        return_attention_mask: Optional[bool] = None,
        return_token_type_ids: Optional[bool] = None,
        **kwargs: Any,
    ) -> BatchEncoding:
        ids, ids0, ids1 = self._prepare_pair_ids(text, text_pair, add_special_tokens, truncation, max_length)

        need_mask = True if return_attention_mask is None else bool(return_attention_mask)
        need_types = bool(return_token_type_ids)
        type_ids = None
        if need_types:
            if ids1 is None:
                type_ids = [[0] * len(ids)]
            else:
                n0 = len(ids0) + (1 if add_special_tokens and self.add_bos_token and self.bos_token_id is not None else 0)
                type_ids = [[0] * min(n0, len(ids)) + [1] * max(0, len(ids) - n0)]

        pad_id = self.pad_token_id if self.pad_token_id is not None else (self.eos_token_id or 0)
        if padding or return_tensors:
            padded = pad_sequences(
                [ids], type_ids, padding=padding, max_length=max_length,
                pad_to_multiple_of=pad_to_multiple_of, pad_token_id=pad_id,
                padding_side=self.padding_side, return_attention_mask=need_mask,
            )
            if return_tensors:
                data = convert_tensors(padded, return_tensors)
            else:
                data = {k: v[0] for k, v in padded.items()}
        else:
            data = {"input_ids": ids}
            if need_mask:
                data["attention_mask"] = [1] * len(ids)
            if type_ids is not None:
                data["token_type_ids"] = type_ids[0]

        return BatchEncoding(data, is_batched=bool(return_tensors), tokens_fn=self.convert_ids_to_tokens)

    def batch_encode_plus(
        self,
        batch_text_or_text_pairs: Sequence[Union[str, Tuple[str, str]]],
        add_special_tokens: bool = True,
        padding: Union[bool, str] = False,
        truncation: Union[bool, str] = False,
        max_length: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
        return_tensors: Optional[str] = None,
        return_attention_mask: Optional[bool] = None,
        return_token_type_ids: Optional[bool] = None,
        **kwargs: Any,
    ) -> BatchEncoding:
        self._require_loaded()
        items = list(batch_text_or_text_pairs)
        eff_max = max_length if max_length is not None else self.model_max_length
        need_mask = True if return_attention_mask is None else bool(return_attention_mask)
        need_types = bool(return_token_type_ids)

        if items and all(isinstance(x, str) for x in items):
            raw_list = self._turbo.tokenize_batch_to_list(items)
            sequences = [
                apply_truncation(
                    self.build_inputs_with_special_tokens(seq) if add_special_tokens else seq,
                    eff_max, truncation, self.truncation_side,
                )
                for seq in raw_list
            ]
            type_ids = [[0] * len(s) for s in sequences] if need_types else None
        else:
            sequences = []
            type_ids = [] if need_types else None
            for item in items:
                if isinstance(item, (tuple, list)) and len(item) == 2:
                    s0, s1 = self._encode_raw_list(item[0]), self._encode_raw_list(item[1])
                    seq = self.build_inputs_with_special_tokens(s0, s1) if add_special_tokens else (s0 + s1)
                    if type_ids is not None:
                        type_ids.append([0] * len(s0) + [1] * max(0, len(seq) - len(s0)))
                else:
                    s0 = self._encode_raw_list(item)  # type: ignore[arg-type]
                    seq = self.build_inputs_with_special_tokens(s0) if add_special_tokens else s0
                    if type_ids is not None:
                        type_ids.append([0] * len(seq))
                sequences.append(apply_truncation(seq, eff_max, truncation, self.truncation_side))

        pad_id = self.pad_token_id if self.pad_token_id is not None else (self.eos_token_id or 0)
        padded = pad_sequences(
            sequences, type_ids, padding=padding, max_length=max_length,
            pad_to_multiple_of=pad_to_multiple_of, pad_token_id=pad_id,
            padding_side=self.padding_side, return_attention_mask=need_mask,
        )
        data = convert_tensors(padded, return_tensors)
        return BatchEncoding(data, is_batched=True, tokens_fn=self.convert_ids_to_tokens)

    def __call__(
        self,
        text: Union[str, Sequence[str]],
        text_pair: Optional[Union[str, Sequence[str]]] = None,
        add_special_tokens: bool = True,
        padding: Union[bool, str] = False,
        truncation: Union[bool, str] = False,
        max_length: Optional[int] = None,
        pad_to_multiple_of: Optional[int] = None,
        return_tensors: Optional[str] = None,
        return_attention_mask: Optional[bool] = None,
        return_token_type_ids: Optional[bool] = None,
        **kwargs: Any,
    ) -> BatchEncoding:
        if isinstance(text, str) and (text_pair is None or isinstance(text_pair, str)):
            return self.encode_plus(
                text, text_pair=text_pair, add_special_tokens=add_special_tokens,
                padding=padding, truncation=truncation, max_length=max_length,
                pad_to_multiple_of=pad_to_multiple_of, return_tensors=return_tensors,
                return_attention_mask=return_attention_mask, return_token_type_ids=return_token_type_ids,
                **kwargs,
            )
        texts = list(text)
        if text_pair is not None:
            pairs = list(text_pair)
            batch_input: Sequence[Any] = list(zip(texts, pairs))
        else:
            batch_input = texts
        return self.batch_encode_plus(
            batch_input, add_special_tokens=add_special_tokens, padding=padding,
            truncation=truncation, max_length=max_length, pad_to_multiple_of=pad_to_multiple_of,
            return_tensors=return_tensors, return_attention_mask=return_attention_mask,
            return_token_type_ids=return_token_type_ids, **kwargs,
        )

    # ── Decoding & Token Conversion ───────────────────────────────────────────

    def convert_tokens_to_ids(self, tokens: Union[str, Sequence[str]]) -> Union[int, List[int]]:
        unk = self.unk_token_id if self.unk_token_id is not None else 1
        if isinstance(tokens, str):
            return self._token_to_id.get(tokens, unk)
        return [self._token_to_id.get(t, unk) for t in tokens]

    def convert_ids_to_tokens(
        self, ids: Union[int, Sequence[int]], skip_special_tokens: bool = False
    ) -> Union[str, List[str]]:
        n = len(self._id_to_token)
        unk_tok = self.unk_token or "<unk>"
        if isinstance(ids, (int, np.integer)):
            tid = int(ids)
            return self._id_to_token[tid] if 0 <= tid < n else unk_tok

        sp = self._special_ids if skip_special_tokens else None
        out: List[str] = []
        for x in ids:
            tid = int(x)
            if sp is not None and tid in sp:
                continue
            out.append(self._id_to_token[tid] if 0 <= tid < n else unk_tok)
        return out

    def convert_tokens_to_string(self, tokens: Sequence[str]) -> str:
        if self._byte_mode == "byte_level":
            buf = bytearray()
            parts: List[str] = []
            for tok in tokens:
                if tok in self.added_tokens_encoder:
                    if buf:
                        parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    parts.append(tok)
                else:
                    buf.extend(_bytelevel_token_to_bytes(tok))
            if buf:
                parts.append(buf.decode("utf-8", errors="replace"))
            return "".join(parts)
        if self._byte_mode == "metaspace":
            return "".join(tokens).replace("▁", " ")
        if self._byte_mode == "wordpiece":
            return " ".join(tokens).replace(" ##", "")
        return "".join(tokens)

    def decode(
        self,
        token_ids: Union[int, Sequence[int], np.ndarray],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: Optional[bool] = None,
        **kwargs: Any,
    ) -> str:
        self._require_loaded()
        if isinstance(token_ids, (int, np.integer)):
            seq: Iterable[int] = [int(token_ids)]
        elif hasattr(token_ids, "tolist") and not isinstance(token_ids, list):
            raw = token_ids.tolist()
            seq = [raw] if isinstance(raw, int) else raw
        else:
            seq = token_ids

        sp = self.all_special_ids if skip_special_tokens else ()
        sp_set = set(sp)

        if self._raw_bytes_tokens is not None:
            buf = bytearray()
            for x in seq:
                tid = int(x)
                if tid in sp_set:
                    continue
                b = self._raw_bytes_tokens.get(tid)
                if b is not None:
                    buf.extend(b)
                elif 0 <= tid < len(self._id_to_token):
                    buf.extend(self._id_to_token[tid].encode("utf-8"))
            return buf.decode("utf-8", errors="replace")

        if self._byte_mode == "byte_level":
            buf = bytearray()
            parts: List[str] = []
            n = len(self._id_to_token)
            for x in seq:
                tid = int(x)
                if tid in sp_set:
                    continue
                if tid < 0 or tid >= n:
                    raise ValueError(f"Token ID {tid} out of range [0, {n - 1}]")
                tok = self._id_to_token[tid]
                if tid in self.added_tokens_decoder:
                    if buf:
                        parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    parts.append(tok)
                else:
                    buf.extend(_bytelevel_token_to_bytes(tok))
            if buf:
                parts.append(buf.decode("utf-8", errors="replace"))
            return "".join(parts)

        n = len(self._id_to_token)
        toks: List[str] = []
        for x in seq:
            tid = int(x)
            if tid in sp_set:
                continue
            if tid < 0 or tid >= n:
                raise ValueError(f"Token ID {tid} out of range [0, {n - 1}]")
            toks.append(self._id_to_token[tid])

        text = "".join(toks)
        if self._byte_mode == "metaspace":
            text = text.replace("▁", " ")
        elif self._byte_mode == "wordpiece":
            text = " ".join(toks).replace(" ##", "")
        return text

    def batch_decode(
        self,
        sequences: Sequence[Union[Sequence[int], np.ndarray]],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: Optional[bool] = None,
        **kwargs: Any,
    ) -> List[str]:
        return [
            self.decode(
                seq,
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
                **kwargs,
            )
            for seq in sequences
        ]

    # ── Chat Templates & Persistence ──────────────────────────────────────────

    def apply_chat_template(
        self,
        conversation: Sequence[Dict[str, Any]],
        chat_template: Optional[str] = None,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        padding: Union[bool, str] = False,
        truncation: bool = False,
        max_length: Optional[int] = None,
        return_tensors: Optional[str] = None,
        return_dict: bool = False,
        continue_final_message: bool = False,
        **kwargs: Any,
    ) -> Any:
        tmpl = self.chat_template if chat_template is None else chat_template
        rendered = render_chat_template(
            conversation,
            tmpl,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            special_tokens={
                "bos_token": self.bos_token,
                "eos_token": self.eos_token,
                "unk_token": self.unk_token,
                "pad_token": self.pad_token,
            },
            **kwargs,
        )
        if not tokenize:
            return rendered
        if return_dict:
            return self(
                rendered, add_special_tokens=False, padding=padding,
                truncation=truncation, max_length=max_length, return_tensors=return_tensors,
            )
        return self.encode(
            rendered, add_special_tokens=False, padding=padding,
            truncation=truncation, max_length=max_length, return_tensors=return_tensors,
        )

    def save_dat(self, path: Union[str, os.PathLike]) -> None:
        self._require_loaded()
        out = Path(path)
        out.write_bytes(bytes(self._vocab_state.dat_buffer))  # type: ignore[union-attr]
        out.with_suffix(".json").write_text(
            json.dumps(self._token_to_id, ensure_ascii=False), encoding="utf-8"
        )

    def save_pretrained(self, save_directory: Union[str, os.PathLike], **kwargs: Any) -> Tuple[str, ...]:
        self._require_loaded()
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        vocab_path = out_dir / "vocab.json"
        cfg_path = out_dir / "tokenizer_config.json"
        vocab_path.write_text(json.dumps(self._token_to_id, ensure_ascii=False), encoding="utf-8")
        cfg: Dict[str, Any] = {
            "tokenizer_class": "CrayonTokenizer",
            "model_max_length": self.model_max_length,
            "add_bos_token": self.add_bos_token,
            "add_eos_token": self.add_eos_token,
            **self.special_tokens_map,
        }
        if self._byte_mode != "none":
            cfg["byte_mode"] = self._byte_mode
        if self.chat_template:
            cfg["chat_template"] = self.chat_template
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        return (str(vocab_path), str(cfg_path))

    def get_info(self) -> Dict[str, Any]:
        return {
            "device": self.device,
            "backend": f"{self.device}_turbo",
            "vocab_loaded": self._loaded,
            "vocab_size": self.vocab_size,
            "byte_mode": self._byte_mode,
            "name_or_path": self.name_or_path,
            "hardware": self._turbo.get_hardware_info() if self._turbo else None,
        }

    def close(self) -> None:
        with self._lock:
            if hasattr(self._turbo, "close"):
                self._turbo.close()
            if self._vocab_state is not None:
                self._vocab_state.close()
                self._vocab_state = None
            self._loaded = False

    def __enter__(self) -> "CrayonTokenizer":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"CrayonTokenizer(name_or_path={self.name_or_path!r}, "
            f"vocab_size={self.vocab_size}, device={self.device!r})"
        )


CrayonVocab = CrayonTokenizer
