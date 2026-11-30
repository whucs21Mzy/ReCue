"""Request-local ReCue trees and state, exposed through SGLang's n-gram API."""

from dataclasses import dataclass, field

import numpy as np
import torch

from recue.continuations import lookahead_chains
from recue.draft import Draft
from recue.head import RootHead
from recue.prior import load_prior_rows
from recue.tree import Automaton


def tree_parents(tree):
    """Recover the parent of each node from the native verification paths."""
    parents = [-1] * len(tree.tree_candidates)
    for path in tree.retrieve_indices:
        for parent, child in zip(path, path[1:]):
            parents[child] = parent
    if any((parent < 0 for parent in parents[1:])):
        raise RuntimeError("ReCue tree contains a node without a parent")
    return parents


@dataclass
class RequestState:
    automaton: object
    draft: Draft
    prefix: list[int]
    pad_tokens: dict[int, int] = field(default_factory=dict)
    tree: object = None
    parents: list[int] | None = None


class ReCueProvider:
    """Own one native ReCue automaton and hidden-state history per request."""

    def __init__(
        self,
        embedding,
        lm_head,
        assets,
        eos_token,
        special_tokens,
        image_token,
        *,
        max_nodes=10000,
        tree_size=64,
        use_cuda_graph=False,
    ):
        self.embedding = embedding
        self.lm_head = lm_head
        self.vocab = lm_head.shape[0]
        self.assets = dict(assets)
        load_prior_rows(assets["prior"])
        self.assets["bank_data"] = {
            key: value.to(lm_head.device) for (key, value) in assets["bank_data"].items()
        }
        self.head = RootHead.load(assets["head"], lm_head.device)
        self.eos_token = int(eos_token)
        self.special_tokens = set(special_tokens)
        self.image_token = int(image_token)
        self.max_nodes = int(max_nodes)
        self.tree_size = tree_size
        self.use_cuda_graph = bool(use_cuda_graph)
        self.states: dict[object, RequestState] = {}
        self._idle_drafts: list[Draft] = []

    def canonical_tokens(self, tokens, pad_tokens=None):
        pad_tokens = pad_tokens or {}
        return [
            token if 0 <= token < self.vocab else pad_tokens.get(token, self.image_token)
            for token in map(int, tokens)
        ]

    @torch.inference_mode()
    def prefill(self, rid, prompt, hidden, last_logits, copy_rows, *, pad_tokens=None):
        prompt = self.canonical_tokens(prompt, pad_tokens)
        if not prompt or hidden.shape[0] != len(prompt) or len(copy_rows) != len(prompt):
            raise ValueError("ReCue prefill token, hidden and Copy rows must align")
        self.erase_match_state([rid])
        if self._idle_drafts:
            draft = self._idle_drafts.pop()
        else:
            draft = Draft(
                self.embedding,
                self.lm_head,
                self.assets,
                text_limit=self.assets.get("text_limit", self.vocab),
                vision_end=self.assets.get("vision_end", self.image_token),
                shared_head=self.head,
                use_cuda_graph=self.use_cuda_graph,
            )
        automaton = Automaton(self.max_nodes)
        draft.seed(automaton, self.eos_token)
        automaton.set_pair_copy(True)
        automaton.update(prompt, copy_rows)
        if len(prompt) > 1:
            automaton.update_pair_rows(prompt[:-1], prompt[1:], copy_rows[1:])
        for index in range(len(prompt) - 9):
            automaton.insert(prompt[index : index + 10])
        automaton.build()
        draft.prefill(prompt, hidden, last_logits.reshape(1, -1), copy_rows)
        self.states[rid] = RequestState(automaton, draft, prompt, pad_tokens or {})

    def synchronize(self):
        pass

    def reset(self):
        self.states.clear()
        self._idle_drafts.clear()

    def erase_match_state(self, req_ids):
        for rid in req_ids:
            state = self.states.pop(rid, None)
            if state is not None and self.use_cuda_graph:
                self._idle_drafts.append(state.draft)

    def batch_put(self, batch_tokens):
        pass

    @torch.inference_mode()
    def batch_get(self, req_ids, batch_tokens, total_lens):
        del total_lens
        requests = []
        for rid, tokens in zip(req_ids, batch_tokens):
            state = self.states.get(rid)
            if state is None:
                raise RuntimeError(f"ReCue missing prefill state for request {rid}")
            context = self.canonical_tokens(tokens, state.pad_tokens)
            if not context:
                raise ValueError("ReCue requires a sampled root")
            known = context[:-1]
            if known and state.prefix[-len(known) :] != known:
                raise RuntimeError(f"ReCue request {rid} prefix is out of sync")
            requests.append((state, context[-1]))
        candidates = [None] * len(requests)
        (all_tokens, all_masks) = ([], [])
        for (state, root), proposed in zip(requests, candidates, strict=True):
            state.draft.prepare_root(root, state.automaton, proposed)
            try:
                continuations = lookahead_chains(
                    state.automaton, root, self.special_tokens, self.eos_token
                )
                tree = state.automaton.retrieve(
                    root,
                    self.tree_size,
                    False,
                    continuations,
                    context=state.prefix[-9:],
                    packed=True,
                )
            finally:
                state.draft.restore_root(state.automaton)
            if len(tree.tree_candidates) != self.tree_size or tree.tree_candidates[0] != root:
                raise RuntimeError(f"ReCue requires a complete {self.tree_size}-node tree")
            state.tree = tree
            state.parents = tree_parents(tree)
            all_tokens.extend(tree.tree_candidates)
            all_masks.append(tree.attn_mask)
        return (
            np.asarray(all_tokens, dtype=np.int64),
            np.asarray(all_masks, dtype=np.bool_).reshape(-1),
        )

    @torch.inference_mode()
    def commit(
        self, req_ids, tokens, hidden, top128, copy_rows, pair_log_probs, accept_index, accept_lens
    ):
        """Write real target rows and advance each request's accepted prefix."""
        width = self.tree_size
        accepted = accept_index.cpu().tolist()
        lengths = accept_lens.cpu().tolist()
        rows = copy_rows.cpu().tolist()
        probabilities = pair_log_probs.cpu().tolist()
        for batch_index, rid in enumerate(req_ids):
            state = self.states[rid]
            tree = state.tree
            parents = state.parents
            if tree is None or parents is None:
                raise RuntimeError("ReCue cannot commit without a prepared tree")
            offset = batch_index * width
            path = [int(i) - offset for i in accepted[batch_index][: lengths[batch_index]]]
            if (
                not path
                or path[0] != 0
                or any((i < 0 or i >= width for i in path))
                or any((parents[child] != parent for (parent, child) in zip(path, path[1:])))
            ):
                raise RuntimeError(f"Invalid ReCue accepted path for request {rid}: {path}")
            ids = tree.tree_candidates
            local_rows = rows[offset : offset + width]
            state.draft.commit(
                tokens[offset : offset + width],
                ids,
                parents,
                path,
                hidden[offset : offset + width],
                None,
                local_rows,
                after_pools=top128[offset : offset + width],
            )
            state.automaton.update(ids, local_rows)
            previous = [state.prefix[-1] if parent < 0 else ids[parent] for parent in parents]
            state.automaton.update_pair_rows(
                previous, ids, local_rows, probabilities[offset : offset + width]
            )
            accepted_tokens = [ids[index] for index in path]
            state.prefix.extend(accepted_tokens)
            for index in range(len(accepted_tokens)):
                if len(state.prefix) < 10 + index:
                    break
                state.automaton.insert(
                    state.prefix[len(state.prefix) - 10 - index : len(state.prefix) - index]
                )
            if len(accepted_tokens) > 1:
                state.automaton.trans_tokens(accepted_tokens[1:])
            state.tree = None
            state.parents = None
