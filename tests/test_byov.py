import base64
import json
import os
import tempfile
import unittest
from pathlib import Path

from crayon import CrayonTokenizer, CrayonVocab


class TestBYOVLoading(unittest.TestCase):
    def test_five_line_developer_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            vpath = Path(tmp) / "vocab.json"
            vpath.write_text(json.dumps(["<PAD>", "<UNK>", "Hello", ",", " ", "world", "!"]), encoding="utf-8")

            tok = CrayonTokenizer.from_pretrained(str(vpath))
            ids = tok.encode("Hello, world!")
            text = tok.decode(ids)

            self.assertEqual(ids, [2, 3, 4, 5, 6])
            self.assertEqual(text, "Hello, world!")
            self.assertIs(CrayonVocab, CrayonTokenizer)

    def test_hf_tokenizer_json_bytelevel_and_added_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            hf_json = {
                "version": "1.0",
                "added_tokens": [
                    {"id": 0, "content": "<|endoftext|>", "special": True},
                    {"id": 1, "content": "<unk>", "special": True},
                ],
                "pre_tokenizer": {"type": "ByteLevel"},
                "decoder": {"type": "ByteLevel"},
                "model": {
                    "type": "BPE",
                    "unk_token": "<unk>",
                    "vocab": {
                        "Hello": 2,
                        "Ġworld": 3,
                        "!": 4,
                        "Ċ": 5,
                        "caf": 6,
                        "Ã©": 7,
                    },
                    "merges": [],
                },
            }
            (tdir / "tokenizer.json").write_text(json.dumps(hf_json), encoding="utf-8")
            (tdir / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<|endoftext|>", "unk_token": "<unk>", "model_max_length": 8192}),
                encoding="utf-8",
            )

            tok = CrayonTokenizer.from_pretrained(tdir, use_cache=True)
            ids = tok.encode("Hello world!\ncafé<|endoftext|>")
            self.assertEqual(ids, [2, 3, 4, 5, 6, 7, 0])
            self.assertEqual(tok.decode(ids, skip_special_tokens=False), "Hello world!\ncafé<|endoftext|>")
            self.assertEqual(tok.decode(ids, skip_special_tokens=True), "Hello world!\ncafé")
            self.assertEqual(tok.model_max_length, 8192)
            self.assertEqual(tok.eos_token_id, 0)

            # Reload hits cached .dat via mmap cleanly
            tok2 = CrayonTokenizer.from_pretrained(tdir, use_cache=True)
            self.assertEqual(tok2.encode("Hello world!"), [2, 3, 4])
            tok.close()
            tok2.close()

    def test_metaspace_vocab_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tokenizer.json"
            hf_json = {
                "version": "1.0",
                "pre_tokenizer": {"type": "Metaspace"},
                "decoder": {"type": "Metaspace"},
                "model": {
                    "type": "Unigram",
                    "vocab": [["<unk>", 0.0], ["hello", -1.0], ["▁world", -1.0]],
                    "unk_token": "<unk>",
                },
            }
            p.write_text(json.dumps(hf_json), encoding="utf-8")
            tok = CrayonTokenizer(p, use_cache=False)
            ids = tok.encode("hello world")
            self.assertEqual(ids, [1, 2])
            self.assertEqual(tok.decode(ids), "hello world")

    def test_tiktoken_file_and_raw_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "cl100k_sample.tiktoken"
            entries = [
                (b"Hello", 0),
                (b" ", 1),
                (b"world", 2),
                (b"\xc3", 3),
                (b"\xa9", 4),
            ]
            lines = [f"{base64.b64encode(b).decode('ascii')} {rank}\n" for b, rank in entries]
            tpath.write_text("".join(lines), encoding="utf-8")

            tok = CrayonTokenizer(tpath, use_cache=False)
            ids = tok.encode("Hello world é")
            self.assertEqual(ids, [0, 1, 2, 1, 3, 4])
            self.assertEqual(tok.decode(ids), "Hello world é")

    def test_vocab_txt_and_save_dat_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            txt_path = tdir / "vocab.txt"
            txt_path.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\nfoo\nbar\n", encoding="utf-8")
            tok = CrayonTokenizer(txt_path, use_cache=False)
            self.assertEqual(tok.unk_token_id, 1)
            self.assertEqual(tok.cls_token_id, 2)
            self.assertEqual(tok.encode("foobar"), [4, 5])

            dat_path = tdir / "exported.dat"
            tok.save_dat(dat_path)
            tok_reloaded = CrayonTokenizer(dat_path)
            self.assertEqual(tok_reloaded.encode("foobar"), [4, 5])
            self.assertEqual(tok_reloaded.decode([4, 5]), "foobar")
            tok_reloaded.close()

    def test_in_memory_dict_and_list(self):
        tok = CrayonTokenizer({"<unk>": 0, "alpha": 5, "beta": 9, " ": 2})
        self.assertEqual(tok.unk_token_id, 0)
        self.assertEqual(tok.encode("alpha beta ?"), [5, 2, 9, 2, 0])
        self.assertEqual(tok.decode([5, 2, 9]), "alpha beta")
        tok.close()

    def test_wordpiece_vocab_txt_and_multi_tokenizer_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "vocab.txt"
            txt_path.write_text("[PAD]\n[UNK]\nplay\n##ing\n", encoding="utf-8")
            tok1 = CrayonTokenizer(txt_path, use_cache=False)
            tok2 = CrayonTokenizer(["<pad>", "<unk>", "hello", " ", "world"])
            self.assertEqual(tok1.get_info()["byte_mode"], "wordpiece")
            self.assertEqual(tok1.encode("play"), [2])
            self.assertEqual(tok2.encode("hello world"), [2, 3, 4])
            # tok1 still uses its own vocabulary after tok2 was loaded
            self.assertEqual(tok1.encode("play"), [2])
            tok1.close()
            self.assertEqual(tok2.encode("hello world"), [2, 3, 4])
            tok2.close()


if __name__ == "__main__":
    unittest.main()
