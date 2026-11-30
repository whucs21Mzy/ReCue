"""Equal reciprocal-rank fusion for one request-local source.

Rank unique pool tokens by 1 / hidden_rank + 1 / history_rank. A token absent
from the source row contributes only its hidden rank. Frozen or missing
sources retain the original packed top8, including its tie behavior.
"""

import torch
import triton
import triton.language as tl

from . import kernels


@triton.jit
def _metadata(ids, code, unique, source_rank):
    source = tl.load(code)
    if (source >= 0) & (source < 256):
        col = tl.program_id(0)
        token = tl.load(ids + col)
        columns = tl.arange(0, 256)
        all_ids = tl.load(ids + columns)
        first = tl.min(tl.where(all_ids == token, columns, 256), 0)
        src_cols = tl.arange(0, 128)
        src_ids = tl.load(ids + 128 + src_cols)
        position = tl.min(tl.where(src_ids == token, src_cols, 128), 0)
        tl.store(unique + col, first == col)
        tl.store(source_rank + col, tl.where(position < 128, position + 1, 0))


@triton.jit
def _score(scores, code, unique, source_rank, hidden_rank, fused):
    source = tl.load(code)
    if (source >= 0) & (source < 256):
        col = tl.program_id(0)
        value = tl.load(scores + col)
        columns = tl.arange(0, 256)
        others = tl.load(scores + columns)
        valid = tl.load(unique + columns) != 0
        ahead = (others > value) | (others == value) & (columns < col)
        hrank = 1 + tl.sum((valid & ahead).to(tl.int32), 0)
        srank = tl.load(source_rank + col)
        combined = 1.0 / hrank.to(tl.float64)
        combined += tl.where(srank > 0, 1.0 / tl.maximum(srank, 1).to(tl.float64), 0.0)
        first = tl.load(unique + col) != 0
        tl.store(hidden_rank + col, tl.where(first, hrank, 2147483647))
        tl.store(fused + col, tl.where(first, combined, -float("inf")))


@triton.jit
def _select(scores, ids, code, hidden_rank, fused, output):
    source = tl.load(code)
    if (source >= 0) & (source < 256):
        columns = tl.arange(0, 256)
        values = tl.load(fused + columns)
        ranks = tl.load(hidden_rank + columns)
        words = tl.load(ids + columns)
        for index in range(8):
            peak = tl.max(values, 0)
            best_rank = tl.min(tl.where(values == peak, ranks, 2147483647), 0)
            best = (values == peak) & (ranks == best_rank)
            tl.store(output + index, tl.sum(tl.where(best, words, 0), 0))
            values = tl.where(best, -float("inf"), values)
    else:
        kernels.top8(scores, ids, output)


class LocalRankFusion:
    """Reuse GPU workspace; keep candidate scores on the device."""

    def __init__(self, device):
        self.unique = torch.empty(256, device=device, dtype=torch.int32)
        self.source_rank = torch.empty_like(self.unique)
        self.hidden_rank = torch.empty_like(self.unique)
        self.fused = torch.empty(256, device=device, dtype=torch.float64)

    def __call__(self, scores, ids, code, output):
        _metadata[256,](ids, code, self.unique, self.source_rank, num_warps=4)
        _score[256,](
            scores,
            code,
            self.unique,
            self.source_rank,
            self.hidden_rank,
            self.fused,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _select[1,](
            scores,
            ids,
            code,
            self.hidden_rank,
            self.fused,
            output,
            num_warps=4,
            enable_fp_fusion=False,
        )
