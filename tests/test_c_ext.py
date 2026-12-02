import mmap
import os
import tempfile
import unittest

from crayon.c_ext import crayon_compiler, crayon_turbo


def _ref_longest_match(vocab_entries, text: str, unk_id: int = 1):
    raw = text.encode("utf-8")
    encoded = [(tok.encode("utf-8") if isinstance(tok, str) else tok, tid) for tok, tid in vocab_entries]
    out = []
    pos = 0
    while pos < len(raw):
        best_id = unk_id
        best_len = 0
        for tb, tid in encoded:
            if tb and raw.startswith(tb, pos) and len(tb) > best_len:
                best_id = tid
                best_len = len(tb)
        out.append(best_id)
        pos += best_len if best_len > 0 else 1
    return out


class TestCExtensions(unittest.TestCase):
    def test_compiler_and_turbo_basic(self):
        vocab = ["<PAD>", "<UNK>", "a", "ab", "abc", " ", "def"]
        blob = crayon_compiler.compile_dat_bytes(vocab)
        self.assertTrue(blob.startswith(b"CRAY"))
        nodes = crayon_turbo.load_dat(blob, 1)
        self.assertGreater(nodes, 0)

        self.assertEqual(crayon_turbo.tokenize("abc").tolist(), [4])
        self.assertEqual(crayon_turbo.tokenize("ab").tolist(), [3])
        self.assertEqual(crayon_turbo.tokenize("x").tolist(), [1])
        self.assertEqual(crayon_turbo.tokenize_to_list("abc def"), [4, 5, 6])

    def test_compile_file_mmap_and_sparse_dict(self):
        vocab = {b"\xff": 500, "hello": 10, " world": 25, " ": 2}
        fd, path = tempfile.mkstemp(suffix=".dat")
        os.close(fd)
        try:
            stats = crayon_compiler.compile_dat(vocab, path)
            self.assertEqual(stats["vocab_size"], 4)
            with open(path, "rb") as fh:
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    crayon_turbo.load_dat(mm, 1)
                    self.assertEqual(crayon_turbo.tokenize("hello world").tolist(), [10, 25])
                finally:
                    crayon_turbo.load_dat(crayon_compiler.compile_dat_bytes(["<PAD>", "<UNK>"]), 1)
                    mm.close()
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def test_longest_match_parity_including_large_parallel_chunks(self):
        vocab = [
            "<PAD>", "<UNK>", " ", "a", "the", " the", "un", "fortunate", "ly",
            "unfortunate", "n't", "'s", "do", "don", "it", "...", "  ", "<|end|>",
        ]
        blob = crayon_compiler.compile_dat_bytes(vocab)
        crayon_turbo.load_dat(blob, 1)

        samples = [
            "",
            "unfortunately",
            "don't do it...  the   the <|end|>",
            "it's unfortunate   don't",
            ("unfortunately don't do it...  the <|end|> " * 12000),
        ]
        entries = [(tok, i) for i, tok in enumerate(vocab)]
        for text in samples:
            got = crayon_turbo.tokenize(text).tolist()
            exp = _ref_longest_match(entries, text, unk_id=1)
            self.assertEqual(got, exp)
            self.assertEqual(crayon_turbo.tokenize_to_list(text), exp)

    def test_batch_and_hardware_info(self):
        vocab = ["<PAD>", "<UNK>", " ", "hello", "world", "test"]
        crayon_turbo.load_dat(crayon_compiler.compile_dat_bytes(vocab), 1)
        batch = ["hello world", "test " * 5000] * 10
        res_np = crayon_turbo.tokenize_batch(batch)
        res_list = crayon_turbo.tokenize_batch_to_list(batch)
        self.assertEqual(len(res_np), len(batch))
        for arr, lst in zip(res_np, res_list):
            self.assertEqual(arr.tolist(), lst)
        self.assertIn("Turbo", crayon_turbo.get_hardware_info())


if __name__ == "__main__":
    unittest.main()
