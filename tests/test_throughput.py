import time
import unittest

from crayon import CrayonTokenizer


class TestThroughput(unittest.TestCase):
    def setUp(self):
        vocab = [chr(i) if i < 128 else bytes([i]) for i in range(256)]
        common = [
            "the", "of", "and", "in", "to", "a", "with", "is", "quick", "brown", "fox",
            "jumps", "over", "lazy", "dog", "natural", "language", "processing",
        ]
        for w in common:
            vocab.extend([w, " " + w])
        vocab.extend(f"word{i}" for i in range(10000))
        self.tok = CrayonTokenizer(vocab)
        self.text = (
            "The quick brown fox jumps over the lazy dog and natural language processing is fast. " * 4000
        )

    def tearDown(self):
        self.tok.close()

    def test_encode_numpy_throughput(self):
        _ = self.tok.encode_numpy(self.text)
        iterations = 10
        t0 = time.perf_counter()
        for _ in range(iterations):
            arr = self.tok.encode_numpy(self.text)
        elapsed = time.perf_counter() - t0
        tps = (len(arr) * iterations) / elapsed
        self.assertGreater(tps, 20_000_000)

    def test_encode_batch_throughput(self):
        batch = [self.text[:2048]] * 256
        _ = self.tok.encode_batch(batch)
        t0 = time.perf_counter()
        res = self.tok.encode_batch(batch)
        elapsed = time.perf_counter() - t0
        tps = sum(len(r) for r in res) / elapsed
        self.assertGreater(tps, 20_000_000)


if __name__ == "__main__":
    unittest.main()
