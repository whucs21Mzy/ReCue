import unittest
from types import SimpleNamespace

import torch
from transformers import LlamaConfig
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig

from recue.models.configuration_qwen3_vl import Qwen3VLTextConfig
from recue.models.kv_cache import initialize_past_key_values
from recue.models.llava_next import ReCueLlamaModel
from recue.models.qwen2_5_vl import Qwen2_5_VLTextModel
from recue.models.qwen3_vl import Qwen3VLTextModel


class TreeAttentionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_each_tree_node_matches_its_serial_prefix(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        settings = dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        cases = [
            (ReCueLlamaModel, LlamaConfig(**settings), False),
            (
                Qwen2_5_VLTextModel,
                Qwen2_5_VLTextConfig(
                    **settings, rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]}
                ),
                True,
            ),
            (
                Qwen3VLTextModel,
                Qwen3VLTextConfig(
                    **settings,
                    head_dim=8,
                    rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
                ),
                True,
            ),
        ]
        # Nodes: 4 -> {5 -> 7, 6 -> 8}.
        paths = [[0], [0, 1], [0, 2], [0, 1, 3], [0, 2, 4]]
        tree_ids = [4, 5, 6, 7, 8]
        mask = torch.zeros(1, 1, 5, 5, dtype=torch.long)
        for i, path in enumerate(paths):
            mask[0, 0, i, path] = 1
        for model_class, config, mrope in cases:
            with self.subTest(model=model_class.__name__):
                config._attn_implementation = "sdpa"
                model = model_class(config).eval()
                kv, _, _ = initialize_past_key_values(
                    SimpleNamespace(config=config, model=model, dtype=torch.float32), 64
                )
                positions = torch.arange(3)[None]
                if mrope:
                    positions = positions.unsqueeze(0).expand(3, -1, -1)
                model(
                    input_ids=torch.tensor([[1, 2, 3]]), position_ids=positions, past_key_values=kv
                )
                model.tree_mask = mask
                positions = torch.tensor([[len(path) + 2 for path in paths]])
                if mrope:
                    positions = positions.unsqueeze(0).expand(3, -1, -1)
                actual = model(
                    input_ids=torch.tensor([tree_ids]), position_ids=positions, past_key_values=kv
                ).last_hidden_state[0]
                model.tree_mask = None
                for i, path in enumerate(paths):
                    ids = [1, 2, 3] + [tree_ids[j] for j in path]
                    positions = torch.arange(len(ids))[None]
                    if mrope:
                        positions = positions.unsqueeze(0).expand(3, -1, -1)
                    expected = model(
                        input_ids=torch.tensor([ids]), position_ids=positions
                    ).last_hidden_state[0, -1]
                    torch.testing.assert_close(actual[i], expected, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
