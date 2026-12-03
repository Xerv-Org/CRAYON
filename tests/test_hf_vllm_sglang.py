import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from crayon import BatchEncoding, CrayonTokenizer


class TestHFVllmSGLangCompatibility(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.model_dir = Path(self.tmpdir.name)
        hf_json = {
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<pad>", "special": True},
                {"id": 1, "content": "<unk>", "special": True},
                {"id": 2, "content": "<s>", "special": True},
                {"id": 3, "content": "</s>", "special": True},
                {"id": 4, "content": "<|im_start|>", "special": True},
                {"id": 5, "content": "<|im_end|>", "special": True},
            ],
            "pre_tokenizer": {"type": "ByteLevel"},
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "hello": 6,
                    "Ġworld": 7,
                    "Ġtest": 8,
                    "user": 9,
                    "assistant": 10,
                    "Ċ": 11,
                },
                "merges": [],
            },
        }
        cfg = {
            "bos_token": "<s>",
            "eos_token": "</s>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "add_bos_token": True,
            "add_eos_token": False,
            "model_max_length": 4096,
            "chat_template": (
                "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}"
                "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
            ),
        }
        (self.model_dir / "tokenizer.json").write_text(json.dumps(hf_json), encoding="utf-8")
        (self.model_dir / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        self.tok = CrayonTokenizer.from_pretrained(self.model_dir, use_cache=False)

    def tearDown(self):
        self.tok.close()
        self.tmpdir.cleanup()

    def test_vllm_tokenizer_like_properties_and_methods(self):
        self.assertTrue(self.tok.is_fast)
        self.assertEqual(self.tok.vocab_size, 12)
        self.assertEqual(len(self.tok), 12)
        self.assertIn("hello", self.tok)
        self.assertEqual(self.tok.bos_token_id, 2)
        self.assertEqual(self.tok.eos_token_id, 3)
        self.assertEqual(self.tok.pad_token_id, 0)
        self.assertEqual(self.tok.unk_token_id, 1)
        self.assertIn("<s>", self.tok.all_special_tokens_extended)
        self.assertIn(2, self.tok.all_special_ids)
        self.assertEqual(len(self.tok.get_vocab()), 12)
        self.assertEqual(len(self.tok.get_added_vocab()), 6)

        # vLLM TokenizerLike.tokenize() returns list[str]
        self.assertEqual(self.tok.tokenize("hello world"), ["hello", "Ġworld"])
        self.assertEqual(self.tok.convert_tokens_to_ids(["hello", "Ġworld"]), [6, 7])
        self.assertEqual(self.tok.convert_ids_to_tokens([6, 7]), ["hello", "Ġworld"])
        self.assertEqual(self.tok.convert_tokens_to_string(["hello", "Ġworld"]), "hello world")

        # encode / decode / batch_decode
        ids = self.tok.encode("hello world")
        self.assertEqual(ids, [2, 6, 7])
        self.assertEqual(self.tok.decode(ids, skip_special_tokens=True), "hello world")
        self.assertEqual(self.tok.decode(ids, skip_special_tokens=False), "<s>hello world")
        self.assertEqual(
            self.tok.batch_decode([[2, 6, 7], [2, 6, 8]], skip_special_tokens=True),
            ["hello world", "hello test"],
        )

    def test_sglang_call_batch_encode_plus_padding_truncation(self):
        enc = self.tok(
            ["hello", "hello world test"],
            padding=True,
            truncation=True,
            max_length=3,
            return_tensors="np",
        )
        self.assertIsInstance(enc, BatchEncoding)
        self.assertIsInstance(enc.input_ids, np.ndarray)
        self.assertEqual(enc.input_ids.shape, (2, 3))
        self.assertEqual(enc["input_ids"].tolist(), [[2, 6, 0], [2, 6, 7]])
        self.assertEqual(enc["attention_mask"].tolist(), [[1, 1, 0], [1, 1, 1]])
        self.assertEqual(enc.tokens(1), ["<s>", "hello", "Ġworld"])

        enc_pair = self.tok.batch_encode_plus(
            [("hello", " world")],
            add_special_tokens=False,
            return_token_type_ids=True,
        )
        self.assertEqual(enc_pair["input_ids"], [[6, 7]])
        self.assertEqual(enc_pair["token_type_ids"], [[0, 1]])

    def test_apply_chat_template_and_save_pretrained(self):
        msgs = [{"role": "user", "content": "hello world"}]
        # Built-in ChatML fallback works with zero third-party dependencies
        rendered = self.tok.apply_chat_template(
            msgs, chat_template="", tokenize=False, add_generation_prompt=True
        )
        self.assertEqual(rendered, "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n")
        ids = self.tok.apply_chat_template(
            msgs, chat_template="", tokenize=True, add_generation_prompt=True
        )
        self.assertEqual(ids, [4, 9, 11, 6, 7, 5, 11, 4, 10, 11])

        try:
            import jinja2  # noqa: F401
        except ImportError:
            pass
        else:
            j_rendered = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            self.assertEqual(j_rendered, rendered)

        out_dir = self.model_dir / "saved"
        self.tok.save_pretrained(out_dir)
        reloaded = CrayonTokenizer.from_pretrained(out_dir, use_cache=False)
        self.assertEqual(reloaded.bos_token, "<s>")
        self.assertEqual(reloaded.get_info()["byte_mode"], "byte_level")
        self.assertEqual(reloaded.encode("hello"), [2, 6])
        reloaded.close()


if __name__ == "__main__":
    unittest.main()
