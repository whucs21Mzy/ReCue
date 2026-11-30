import unittest
from types import SimpleNamespace

import torch

from recue.draft import merge_root_row
from recue.models.kv_cache import initialize_past_key_values


class StateTests(unittest.TestCase):
    def test_root_row_preserves_verified_top_one_and_deduplicates(self):
        row = list(range(8))
        self.assertEqual(merge_root_row(row, [5, 4, 3, 2], True), row)
        self.assertEqual(merge_root_row(row, [9, 9, 5, 10], True), [0, 9, 5, 10, 1, 2, 3, 4])
        self.assertEqual(merge_root_row(row, [9, 5], False), [9, 5, 0, 1, 2, 3, 4, 6])

    def test_tree_kv_commit_uses_original_rows(self):
        model = SimpleNamespace(
            config=SimpleNamespace(
                max_position_embeddings=32,
                hidden_size=8,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=2,
            ),
            model=SimpleNamespace(
                layers=[SimpleNamespace(self_attn=SimpleNamespace(q_proj=torch.nn.Linear(8, 8)))]
            ),
            dtype=torch.float32,
        )
        layers, storage, cursors = initialize_past_key_values(model, 16)
        values = torch.arange(20, dtype=torch.float32).reshape(1, 1, 5, 4)
        for pair in layers:
            for cache in pair:
                self.assertTrue(torch.equal(cache.cat(values), values))
                cache.copy(torch.tensor([0, 2, 4]), prev_length=1)
                self.assertTrue(torch.equal(cache.data[..., 1:4, :], values[..., [0, 2, 4], :]))
                self.assertEqual(cache.shape, (1, 1, 4, 4))
        self.assertEqual(storage[0].shape, (4, 1, 1, 16, 4))
        self.assertTrue(torch.equal(cursors, torch.full((4,), 4)))


if __name__ == "__main__":
    unittest.main()
