"""Tests for VaindAI token and positional embeddings."""

import unittest

try:
    import torch
    from model.embedding import TokenPositionEmbedding
except ImportError:
    torch = None
    TokenPositionEmbedding = None


@unittest.skipIf(torch is None, "PyTorch is not installed.")
class TokenPositionEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.embedding = TokenPositionEmbedding(
            vocab_size=32,
            embedding_dim=16,
            max_seq_len=8,
        )

    def test_output_shape(self):
        token_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        output = self.embedding(token_ids)
        self.assertEqual(tuple(output.shape), (2, 3, 16))

    def test_position_embeddings_are_added(self):
        token_ids = torch.tensor([[7, 7]], dtype=torch.long)
        output = self.embedding(token_ids)
        self.assertFalse(torch.equal(output[:, 0, :], output[:, 1, :]))

    def test_rejects_sequence_longer_than_context(self):
        token_ids = torch.zeros((1, 9), dtype=torch.long)
        with self.assertRaises(ValueError):
            self.embedding(token_ids)

    def test_rejects_non_batch_input(self):
        token_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        with self.assertRaises(ValueError):
            self.embedding(token_ids)


if __name__ == "__main__":
    unittest.main()
