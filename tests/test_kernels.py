import os
import random
import unittest

import torch

from recue import kernels
from recue.ranking import LocalRankFusion


def rank_reference(ids, scores):
    columns = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
    ranked = list(dict.fromkeys(ids[i] for i in columns))
    source_rank = {token: rank for rank, token in enumerate(ids[128:], 1)}
    hidden_rank = {token: rank for rank, token in enumerate(ranked, 1)}
    return sorted(
        ranked,
        key=lambda token: (
            -(1 / hidden_rank[token] + (1 / source_rank[token] if token in source_rank else 0)),
            hidden_rank[token],
        ),
    )[:8]


@unittest.skipUnless(
    torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
    "Requires CUDA or TRITON_INTERPRET=1",
)
class KernelTests(unittest.TestCase):
    def setUp(self):
        self.device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"

    def test_local_rank_fusion_matches_reference_with_duplicates_and_ties(self):
        rng = random.Random(17)
        ranker = LocalRankFusion(self.device)
        for overlap in [0, 64, 128]:
            current = rng.sample(range(128), 128)
            historical = rng.sample(range(overlap), overlap) + list(range(128, 256 - overlap))
            rng.shuffle(historical)
            ids = current + historical
            score_by_token = {token: float(rng.randrange(12)) for token in set(ids)}
            scores = [score_by_token[token] for token in ids]
            for source in [0, 255]:
                output = torch.empty(8, device=self.device, dtype=torch.long)
                ranker(
                    torch.tensor(scores, device=self.device),
                    torch.tensor(ids, device=self.device),
                    torch.tensor([source], dtype=torch.int32, device=self.device),
                    output,
                )
                self.assertEqual(output.tolist(), rank_reference(ids, scores))

    def test_bank_sources_use_state_scores(self):
        ids = torch.arange(128, device=self.device).repeat(2)
        scores = -ids.float()
        ranker = LocalRankFusion(self.device)
        for source in [-1, -257, 2147483647]:
            original = torch.empty(8, device=self.device, dtype=torch.long)
            fused = torch.empty_like(original)
            kernels.top8[(1,)](scores, ids, original, num_warps=4)
            ranker(
                scores, ids, torch.tensor([source], dtype=torch.int32, device=self.device), fused
            )
            self.assertTrue(torch.equal(fused, original))

    def test_transition_requires_a_local_same_root_record(self):
        width, capacity = 32, 4
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        query = torch.randn(width, device=self.device, dtype=dtype)
        deltas = torch.randn(capacity, width, device=self.device)
        tokens = torch.tensor([17, 18, -1, -1], device=self.device)
        root = torch.tensor([17], device=self.device)
        for source in [0, 1, -1, 2147483647]:
            state = torch.randn_like(query)
            original = state.clone()
            counter = torch.zeros(1, device=self.device, dtype=torch.int32)
            kernels.apply_transition[(1,)](
                query,
                root,
                torch.tensor([source], device=self.device, dtype=torch.int32),
                tokens,
                deltas,
                state,
                counter,
                H=width,
                BANK=capacity,
                D=width,
                num_warps=4,
            )
            expected = (query.float() + deltas[0]).to(dtype) if source == 0 else original
            self.assertTrue(torch.equal(state, expected))
            self.assertEqual(int(counter), int(source == 0))


if __name__ == "__main__":
    unittest.main()
