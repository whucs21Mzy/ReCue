"""Select and rank root successors from visually conditioned target states."""

import torch
import torch.nn.functional as F
import triton

from . import kernels
from .head import RootHead
from .prior import CopyPrior
from .ranking import LocalRankFusion


def merge_root_row(original, ranked, has_private_row, proposal_limit=4):
    """Merge proposals into an 8-wide Copy row, protecting the target top-one.

    If all proposals already occur in a target-generated row, preserve its order.
    Otherwise, keep its first candidate, insert the proposals, then fill from
    the original row. Deduplication happens here, once.
    """
    candidates = list(dict.fromkeys((int(token) for token in ranked)))[:proposal_limit]
    if not candidates or (has_private_row and (not set(candidates) - set(original))):
        return list(original)
    preferred = ([original[0]] if has_private_row else []) + candidates + list(original)
    return (list(dict.fromkeys(preferred)) + [0] * 8)[:8]


class Draft(CopyPrior):
    """Request-local state history and root proposals."""

    def __init__(
        self,
        embedding,
        lm_head,
        assets,
        *,
        text_limit=151643,
        vision_end=151653,
        shared_head=None,
        use_cuda_graph=False,
    ):
        (self.embedding, self.lm_head) = (embedding, lm_head)
        self.device = lm_head.device
        (self.vocab, self.hidden) = lm_head.shape
        self.hidden_block_size = triton.next_power_of_2(self.hidden)
        assert embedding.shape == lm_head.shape and lm_head.dtype == torch.bfloat16
        self.text_limit = min(text_limit, self.vocab)
        self.vision_end = vision_end
        self.history_capacity = 256
        self.history_hits = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.global_sources = {
            key: value.to(self.device) for (key, value) in assets["bank_data"].items()
        }
        self.head = (
            shared_head if shared_head is not None else RootHead.load(assets["head"], self.device)
        )
        super().__init__(self.vocab, assets)
        self.proposal_limit = assets["root_width"]
        self.root_token_gpu = torch.zeros(1, device=self.device, dtype=torch.long)
        self.context_state = torch.zeros((1, self.hidden), device=self.device, dtype=torch.bfloat16)
        self.bonus_candidates = torch.zeros(128, device=self.device, dtype=torch.long)
        self.history_tokens = torch.full(
            (self.history_capacity,), -1, device=self.device, dtype=torch.long
        )
        self.history_keys = torch.zeros((self.history_capacity, self.hidden), device=self.device)
        self.history_embeddings = torch.zeros_like(self.history_keys)
        self.history_deltas = torch.zeros_like(self.history_keys)
        self.history_candidates = torch.zeros(
            (self.history_capacity, 128), device=self.device, dtype=torch.long
        )
        self.history_cursor = torch.zeros(1, device=self.device, dtype=torch.int32)
        self.source_count = self.history_capacity + self.global_sources["index"].shape[1]
        self.source_scores = torch.empty(self.source_count, device=self.device)
        self.source_tokens = torch.empty(self.source_count, device=self.device, dtype=torch.int32)
        self.source_code = torch.empty(1, device=self.device, dtype=torch.int32)
        self.head_features = torch.empty(
            (1, 2 * self.hidden), device=self.device, dtype=torch.bfloat16
        )
        self.predicted_state = None
        self.candidate_scores = torch.empty(256, device=self.device)
        self.candidate_ids = torch.empty(256, device=self.device, dtype=torch.long)
        self.top_candidates = torch.empty(8, device=self.device, dtype=torch.long)
        self.rank_fusion = LocalRankFusion(self.device)
        self.commit_metadata_cpu = torch.zeros(66, dtype=torch.int32, pin_memory=True)
        self.commit_metadata = torch.zeros(66, device=self.device, dtype=torch.int32)
        self.reset()
        self.proposal_graph = None
        if use_cuda_graph:
            self._capture_proposal()

    def _capture_proposal(self):
        """Capture the unchanged proposal computation on this request's buffers."""
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._propose_gpu()
            with torch.cuda.graph(graph, stream=stream):
                self._propose_gpu()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.proposal_graph = graph
        self.reset()

    def reset(self):
        """Clear request-local state; keep the frozen source bank and weights."""
        self.history_tokens.fill_(-1)
        self.history_candidates.zero_()
        self.history_cursor.zero_()
        self.copy_rows = {}
        self.head_calls = 0
        self.history_hits.zero_()

    @torch.inference_mode()
    def prefill(self, prompt, hidden, logits, copied):
        """Build source records from text positions after the last visual marker.

        Each source stores its token, normalized pre-token state/embedding and
        the target's top128 successors. State increments retain their raw scale. The final prompt state becomes q.
        """
        self.reset()
        start = max(
            [index + 1 for (index, token) in enumerate(prompt) if token == self.vision_end] or [1]
        )
        positions = [
            index
            for index in range(max(1, start), len(prompt))
            if 0 <= prompt[index] < self.text_limit
        ][-self.history_capacity :]
        count = len(positions)
        if count:
            position_ids = torch.tensor(positions, device=self.device, dtype=torch.long)
            token_ids = torch.tensor([prompt[index] for index in positions], device=self.device)
            before = hidden.index_select(0, position_ids - 1).float()
            after = hidden.index_select(0, position_ids).float()
            self.history_keys[:count].copy_(F.normalize(before, dim=-1))
            self.history_deltas[:count].copy_(after - before)
            self.history_embeddings[:count].copy_(
                F.normalize(F.embedding(token_ids, self.embedding).float(), dim=-1)
            )
            self.history_candidates[:count].copy_(
                F.linear(after.to(self.lm_head.dtype), self.lm_head).topk(128, -1).indices
            )
            self.history_tokens[:count].copy_(token_ids)
        self.history_cursor.fill_(count % self.history_capacity)
        self.context_state[0].copy_(hidden[-1])
        self.bonus_candidates.copy_(logits[-1].topk(128, -1).indices)
        self.copy_rows.update(((token, row[:8]) for (token, row) in zip(prompt, copied)))

    @torch.inference_mode()
    def launch_proposal(self, root_token):
        """Enqueue source selection and scoring on this request's GPU buffers."""
        self.root_token_gpu.fill_(root_token)
        if self.proposal_graph is None:
            self._propose_gpu()
        else:
            self.proposal_graph.replay()
        self.head_calls += 1

    @torch.inference_mode()
    def propose(self, root_token):
        """Return the top-eight IDs before deduplication."""
        self.launch_proposal(root_token)
        return [token for token in self.top_candidates.tolist() if token >= 0]

    def _propose_gpu(self):
        """Select, predict and rank; CPU merging happens after the GPU result."""
        self._select_source()
        self._predict_state()
        self._rank_candidates()

    def _select_source(self):
        """Prefer a same-root record, then maximize context + token similarity."""
        global_sources = self.global_sources
        global_slots = global_sources["index"].shape[1]
        kernels.score_sources[self.source_count,](
            self.root_token_gpu,
            self.context_state,
            self.history_keys,
            self.history_embeddings,
            self.history_tokens,
            self.history_cursor,
            self.embedding,
            global_sources["index"],
            global_sources["previous"],
            self.source_scores,
            self.source_tokens,
            H=self.hidden,
            BANK=self.history_capacity,
            GP=global_slots,
            D=self.hidden_block_size,
            num_warps=4,
        )
        kernels.choose_source[1,](
            self.root_token_gpu,
            self.source_scores,
            self.source_tokens,
            global_sources["index"],
            self.source_code,
            BANK=self.history_capacity,
            GP=global_slots,
            WIDTH=self.source_count,
            N=triton.next_power_of_2(self.source_count),
            num_warps=4,
        )

    def _predict_state(self):
        """Estimate the post-root state using a compatible transition or the predictor."""
        kernels.make_features[1,](
            self.root_token_gpu,
            self.context_state,
            self.embedding,
            self.head_features,
            H=self.hidden,
            D=self.hidden_block_size,
            num_warps=4,
            enable_fp_fusion=False,
        )
        self.predicted_state = self.head(self.head_features, self.context_state)
        kernels.apply_transition[1,](
            self.context_state,
            self.root_token_gpu,
            self.source_code,
            self.history_tokens,
            self.history_deltas,
            self.predicted_state,
            self.history_hits,
            H=self.hidden,
            BANK=self.history_capacity,
            D=self.hidden_block_size,
            num_warps=4,
        )

    def _rank_candidates(self):
        """Score current and retrieved candidates through the frozen language head."""
        global_sources = self.global_sources
        kernels.project[256,](
            self.predicted_state,
            self.bonus_candidates,
            self.source_code,
            self.history_candidates,
            global_sources["pools"],
            self.lm_head,
            self.candidate_scores,
            self.candidate_ids,
            H=self.hidden,
            GLOBAL_STRIDE=global_sources["pools"].shape[1],
            D=self.hidden_block_size,
            num_warps=4,
        )
        self.rank_fusion(
            self.candidate_scores, self.candidate_ids, self.source_code, self.top_candidates
        )

    def prepare_root(self, root_token, automaton, candidates=None):
        """Temporarily install the proposed row for the next tree retrieval."""
        if candidates is None:
            candidates = self.propose(root_token)
        self.original_row = self.copy_rows.get(root_token, self.prior_rows.get(root_token, [0] * 8))
        self.prepared_root_row = merge_root_row(
            self.original_row, candidates, root_token in self.copy_rows, self.proposal_limit
        )
        self.active_root = root_token
        self.changed_row = self.prepared_root_row != self.original_row
        if self.changed_row:
            automaton.update([root_token], [self.prepared_root_row])

    def restore_root(self, automaton):
        """Undo the temporary row after retrieval, before real target writeback."""
        if self.changed_row:
            automaton.update([self.active_root], [self.original_row])

    @torch.inference_mode()
    def commit(self, tree, tokens, parents, path, hidden, logits, copied, after_pools=None):
        """Store target-verified sources; advance q along the accepted path.

        All verified tree nodes may supply future candidates. Only the last
        accepted node supplies the next current state and bonus candidates.
        The predicted state z is never stored in target KV or source history.
        """
        nodes = tree.numel()
        assert 2 <= nodes <= 64 and len(parents) == nodes
        self.commit_metadata_cpu[0] = nodes
        self.commit_metadata_cpu[1] = path[-1]
        self.commit_metadata_cpu[2 : 2 + nodes] = torch.tensor(parents, dtype=torch.int32)
        self.commit_metadata.copy_(self.commit_metadata_cpu, non_blocking=True)
        if after_pools is None:
            after_pools = logits.topk(128, -1).indices
        kernels.store_verified[nodes,](
            self.history_tokens,
            self.history_keys,
            self.history_embeddings,
            self.history_candidates,
            tree,
            hidden.contiguous(),
            self.commit_metadata[2:],
            self.context_state,
            self.embedding,
            after_pools,
            self.history_cursor,
            H=self.hidden,
            BANK=self.history_capacity,
            D=self.hidden_block_size,
            TEXT_LIMIT=self.text_limit,
            deltas=self.history_deltas,
            num_warps=4,
        )
        kernels.finish_verified[1,](
            hidden,
            after_pools,
            self.context_state,
            self.bonus_candidates,
            self.history_cursor,
            self.commit_metadata,
            H=self.hidden,
            D=self.hidden_block_size,
            BANK=self.history_capacity,
            num_warps=4,
        )
        self.copy_rows.update(((int(token), row[:8]) for (token, row) in zip(tokens, copied)))
