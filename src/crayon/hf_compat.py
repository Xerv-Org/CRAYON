"""Hugging Face / vLLM / SGLang protocol helpers (BatchEncoding, padding, chat templates)."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np


class BatchEncoding(dict):
    """Dict subclass matching Hugging Face BatchEncoding attribute & helper contract."""

    def __init__(
        self,
        data: Dict[str, Any],
        *,
        is_batched: bool = False,
        tokens_fn: Optional[Any] = None,
    ) -> None:
        super().__init__(data)
        self._is_batched = is_batched
        self._tokens_fn = tokens_fn

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    @property
    def data(self) -> Dict[str, Any]:
        return dict(self)

    def keys(self):
        return super().keys()

    def to(self, device: Any) -> "BatchEncoding":
        for k, v in self.items():
            if hasattr(v, "to"):
                self[k] = v.to(device)
        return self

    def tokens(self, batch_index: int = 0) -> List[str]:
        ids = self["input_ids"]
        seq = ids[batch_index] if self._is_batched else ids
        if hasattr(seq, "tolist"):
            seq = seq.tolist()
        if self._tokens_fn is not None:
            return self._tokens_fn(seq)
        return [str(i) for i in seq]


def apply_truncation(
    ids: List[int],
    max_length: Optional[int],
    truncation: Union[bool, str],
    truncation_side: str,
) -> List[int]:
    if not truncation or truncation == "do_not_truncate" or max_length is None or max_length <= 0:
        return ids
    if len(ids) <= max_length:
        return ids
    if truncation_side == "left":
        return ids[len(ids) - max_length :]
    return ids[:max_length]


def pad_sequences(
    sequences: List[List[int]],
    type_ids: Optional[List[List[int]]],
    *,
    padding: Union[bool, str],
    max_length: Optional[int],
    pad_to_multiple_of: Optional[int],
    pad_token_id: int,
    padding_side: str,
    return_attention_mask: bool,
) -> TupleDict:
    if not sequences:
        out: Dict[str, Any] = {"input_ids": []}
        if return_attention_mask:
            out["attention_mask"] = []
        if type_ids is not None:
            out["token_type_ids"] = []
        return out

    do_pad = padding is True or padding in ("longest", "max_length")
    if do_pad:
        if padding == "max_length" and max_length is not None:
            target = max_length
        else:
            target = max(len(s) for s in sequences)
        if pad_to_multiple_of and pad_to_multiple_of > 1:
            rem = target % pad_to_multiple_of
            if rem:
                target += pad_to_multiple_of - rem
    else:
        target = -1

    padded_ids: List[List[int]] = []
    masks: List[List[int]] = []
    padded_types: List[List[int]] = []

    for idx, seq in enumerate(sequences):
        cur_len = len(seq)
        pad_len = max(0, target - cur_len) if target > 0 else 0
        if pad_len == 0:
            padded_ids.append(seq)
            if return_attention_mask:
                masks.append([1] * cur_len)
            if type_ids is not None:
                padded_types.append(type_ids[idx])
            continue

        pad_block = [pad_token_id] * pad_len
        mask_pad = [0] * pad_len
        mask_ones = [1] * cur_len
        if padding_side == "left":
            padded_ids.append(pad_block + seq)
            if return_attention_mask:
                masks.append(mask_pad + mask_ones)
            if type_ids is not None:
                padded_types.append([0] * pad_len + type_ids[idx])
        else:
            padded_ids.append(seq + pad_block)
            if return_attention_mask:
                masks.append(mask_ones + mask_pad)
            if type_ids is not None:
                padded_types.append(type_ids[idx] + [0] * pad_len)

    out = {"input_ids": padded_ids}
    if return_attention_mask:
        out["attention_mask"] = masks
    if type_ids is not None:
        out["token_type_ids"] = padded_types
    return out


TupleDict = Dict[str, Any]


def convert_tensors(data: Dict[str, Any], return_tensors: Optional[str]) -> Dict[str, Any]:
    if not return_tensors:
        return data
    if return_tensors == "np":
        return {k: np.asarray(v, dtype=np.int64) for k, v in data.items()}
    if return_tensors == "pt":
        try:
            import torch
        except ImportError as exc:
            raise ImportError("PyTorch is required for return_tensors='pt'") from exc
        return {k: torch.tensor(v, dtype=torch.long) for k, v in data.items()}
    raise ValueError(f"Unsupported return_tensors={return_tensors!r}. Expected None, 'np', or 'pt'.")


def render_chat_template(
    conversation: Sequence[Dict[str, Any]],
    chat_template: Optional[str],
    *,
    add_generation_prompt: bool = False,
    continue_final_message: bool = False,
    special_tokens: Optional[Dict[str, Optional[str]]] = None,
    **kwargs: Any,
) -> str:
    if not chat_template:
        # Clean ChatML fallback when no template is embedded in tokenizer_config.json
        parts: List[str] = []
        for msg in conversation:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    try:
        from jinja2 import BaseLoader, Environment
    except ImportError as exc:
        raise ImportError("Jinja2 is required for apply_chat_template()") from exc

    def _raise_exception(msg: str) -> None:
        raise ValueError(msg)

    env = Environment(loader=BaseLoader(), trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = _raise_exception
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, **kw)
    tmpl = env.from_string(chat_template)

    ctx: Dict[str, Any] = {
        "messages": list(conversation),
        "add_generation_prompt": add_generation_prompt,
        "continue_final_message": continue_final_message,
    }
    if special_tokens:
        ctx.update(special_tokens)
    ctx.update(kwargs)
    return tmpl.render(**ctx)
