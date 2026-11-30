"""ReCue trees and target-state capture in SGLang."""

import torch
import torch.nn.functional as F
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.speculative.eagle_utils import eagle_sample
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.ngram_worker import NGRAMWorker, _derive_tree_links
from sglang.srt.speculative.spec_utils import (
    GrammarTree,
    build_grammar_vocab_mask,
    commit_mamba_states_after_verify,
    move_accept_tokens_to_target_kvcache,
    record_stream_for_v2_verify,
)
from sglang.srt.utils.async_probe import maybe_detect_inf, maybe_detect_nan
from sglang.srt.utils.nvtx_utils import operations_nvtx_range

from recue.assets import load_assets

from .provider import ReCueProvider


def _target_embedding_and_head(model):
    """Read weights from native models and the Transformers fallback."""
    if hasattr(model, "get_embed_and_head"):
        return model.get_embed_and_head()
    try:
        return (model.model.get_input_embeddings().weight, model.lm_head.weight)
    except AttributeError as exc:
        raise ValueError("ReCue cannot find the target embedding and LM head") from exc


def _prefill_copy_chunks(tokens, chunk_size=64):
    """Project chunks containing the final row for a token or token pair."""
    last_token = {}
    last_pair = {}
    for index, token in enumerate(tokens):
        last_token[token] = index
        if index:
            last_pair[tokens[index - 1], token] = index
    return {index // chunk_size for index in (*last_token.values(), *last_pair.values())}


def _multimodal_pad_tokens(multimodal, image_token):
    if multimodal is None:
        return {}
    tokens = {}
    for item in multimodal.mm_items:
        if item.is_video() and multimodal.video_token_id is not None:
            tokens[item.pad_value] = multimodal.video_token_id
        elif item.is_image():
            tokens[item.pad_value] = image_token
    return tokens


class ReCueWorker(NGRAMWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_trie_depth = 10
        config = self.model_runner.model_config
        model = self.model_runner.model
        (embedding, lm_head) = _target_embedding_and_head(model)
        vocab = config.vocab_size
        if embedding.dtype != torch.bfloat16 or lm_head.dtype != torch.bfloat16:
            raise ValueError("ReCue currently requires BF16 target embeddings and LM head")
        if embedding.shape != lm_head.shape or lm_head.shape[0] != vocab:
            raise ValueError("ReCue currently requires an unsharded, unpadded target vocabulary")
        assets = load_assets(config.model_path)
        hf_config = config.hf_config
        image_token = getattr(hf_config, "image_token_id", None)
        if image_token is None:
            image_token = getattr(hf_config, "image_token_index", None)
        if image_token is None:
            raise ValueError("ReCue requires a multimodal image token")
        if assets["key"].startswith("qwen"):
            assets["text_limit"] = 151643
            assets["vision_end"] = 151653
        else:
            assets["text_limit"] = image_token
            assets["vision_end"] = image_token
        tokenizer = self.target_worker.tokenizer
        eos_token = tokenizer.eos_token_id
        if eos_token is None:
            eos_token = hf_config.eos_token_id
        if isinstance(eos_token, (list, tuple)):
            eos_token = eos_token[0]
        self.ngram_corpus = ReCueProvider(
            embedding,
            lm_head,
            assets,
            eos_token,
            tokenizer.all_special_ids,
            image_token,
            max_nodes=10000,
            tree_size=self.draft_token_num,
            use_cuda_graph=self.server_args.cuda_graph_config.decode.backend == Backend.FULL,
        )
        self._pending = None

    def _recue_verify_capture_mode(self):
        return CaptureHiddenMode.FULL

    def note_request_finished(self, *, rid, natural_stop):
        del natural_stop
        self.ngram_corpus.erase_match_state([rid])
        self._prev_decode_rids.discard(rid)

    def _recue_prefill_capture_mode(self, batch):
        return CaptureHiddenMode.FULL if batch.forward_mode.is_extend() else None

    @torch.inference_mode()
    def _warm_prompt_tokenbin(self, batch, hidden_states):
        """Capture real prefill states and Copy rows, with bounded projection memory."""
        lengths = [int(length) for length in batch.extend_lens]
        total = sum(lengths)
        if hidden_states is None or hidden_states.ndim != 2 or hidden_states.shape[0] < total:
            raise RuntimeError("ReCue did not receive the full prefill hidden states")
        if any((len(req.prefix_indices) for req in batch.reqs)):
            raise RuntimeError("ReCue requires uncached, unchunked prefill")
        hidden_states = hidden_states[:total]
        tokens = self._prompt_warmup_token_ids(batch, lengths, hidden_states.device).tolist()
        offset = 0
        for req, length in zip(batch.reqs, lengths):
            if length <= 0:
                raise RuntimeError("ReCue cannot initialize an empty prefill")
            end = offset + length
            states = hidden_states[offset:end]
            pad_tokens = _multimodal_pad_tokens(
                req.multimodal_inputs, self.ngram_corpus.image_token
            )
            prompt = self.ngram_corpus.canonical_tokens(tokens[offset:end], pad_tokens)
            needed_chunks = _prefill_copy_chunks(prompt)
            rows = [[0] * 8 for _ in range(length)]
            last_logits = None
            for start in range(0, length, 64):
                if start // 64 not in needed_chunks:
                    continue
                logits = F.linear(states[start : start + 64], self.ngram_corpus.lm_head)
                rows[start : start + 64] = logits.topk(8, dim=-1).indices.tolist()
                if start + 64 >= length:
                    last_logits = logits[-1].clone()
            self.ngram_corpus.prefill(
                req.rid, prompt, states, last_logits, rows, pad_tokens=pad_tokens
            )
            offset = end

    @torch.inference_mode()
    def _update_copy_logits(self, batch, logits_output):
        """Capture real verify rows before sampling can modify the logits."""
        count = len(batch.reqs) * self.draft_token_num
        logits = logits_output.next_token_logits[:count]
        hidden = logits_output.hidden_states
        if hidden is None or hidden.ndim != 2 or hidden.shape[0] < count:
            raise RuntimeError("ReCue did not receive every verify hidden state")
        top8 = logits.topk(8, dim=-1).indices
        self._pending = (
            hidden[:count],
            logits.topk(128, dim=-1).indices,
            top8,
            logits.gather(-1, top8).double().log_softmax(-1),
        )

    def _after_recue_verify(self, batch, logits_output, accept_index, accept_lens):
        if self._pending is None:
            raise RuntimeError("ReCue verify state is missing")
        (hidden, top128, top8, pair_probabilities) = self._pending
        self.ngram_corpus.commit(
            [req.rid for req in batch.reqs],
            batch.spec_info.draft_token,
            hidden,
            top128,
            top8,
            pair_probabilities,
            accept_index,
            accept_lens,
        )
        self._pending = None

    @staticmethod
    def _prompt_warmup_token_ids(batch, prompt_lens: list[int], device) -> torch.Tensor:
        """EXTEND token ids aligned with ``prompt_lens``, from request fill ids.

        Prefer ``Req.get_fill_ids()`` over ``batch.input_ids``. After a prefill
        CUDA-graph replay, ``ScheduleBatch.input_ids`` can alias a padded
        static buffer whose tail is intentionally left stale. Fill ids keep
        the prompt TokenBin keys identical to the scheduler's EXTEND chunk.
        """
        total = sum((int(x) for x in prompt_lens))
        reqs = getattr(batch, "reqs", None)
        if reqs is not None and len(reqs) == len(prompt_lens):
            pieces: list[int] = []
            aligned = True
            for req, length in zip(reqs, prompt_lens):
                length = int(length)
                if length <= 0:
                    continue
                fill = req.get_fill_ids()
                prefix = len(req.prefix_indices)
                chunk = fill[prefix : prefix + length]
                if len(chunk) != length:
                    aligned = False
                    break
                pieces.extend((int(token) for token in chunk))
            if aligned and len(pieces) == total:
                return torch.tensor(pieces, dtype=torch.int64, device=device)
        input_ids = getattr(batch, "input_ids", None)
        if input_ids is None or input_ids.numel() < total:
            raise ValueError(
                f"ReCue prefill could not recover EXTEND token ids (total={total}, input_ids={(None if input_ids is None else tuple(input_ids.shape))})."
            )
        return input_ids[:total].to(device=device, dtype=torch.int64)

    def forward_batch_generation(self, batch, on_publish=None) -> GenerationBatchResult:
        fwd_stream = torch.get_device_module(self.device).current_stream()
        record_stream_for_v2_verify(batch, None, fwd_stream)
        bs = len(batch.reqs)
        set_time_batch(batch.reqs, "set_spec_draft_start_time", trace_only=True)
        with operations_nvtx_range("recue.prepare_tree"):
            self._prepare_for_speculative_decoding(batch)
        set_time_batch(batch.reqs, "set_spec_draft_end_time", trace_only=True)
        verify_input: NgramVerifyInput = batch.spec_info
        accept_lens = torch.ones(bs, dtype=torch.int32, device=self.device)
        if batch.forward_mode.is_target_verify():
            with operations_nvtx_range("recue.target_verify"):
                batch_result = self.target_worker.forward_batch_generation(
                    batch, is_verify=True, capture_hidden_mode=self._recue_verify_capture_mode()
                )
            (logits_output, can_run_cuda_graph) = (
                batch_result.logits_output,
                batch_result.can_run_cuda_graph,
            )
            with operations_nvtx_range("recue.extract_candidates"):
                self._update_copy_logits(batch, logits_output)
            verify_input = batch.spec_info
            grammar_mask = None
            if batch.has_grammar:
                (mask, req_drafts) = self.grammar_tree_host
                (retrieve_next_token_cpu, retrieve_next_sibling_cpu) = _derive_tree_links(
                    mask, bs, self.draft_token_num
                )
                grammar_mask = build_grammar_vocab_mask(
                    reqs=batch.reqs,
                    tree=GrammarTree.from_host(
                        retrieve_next_token_cpu,
                        retrieve_next_sibling_cpu,
                        torch.from_numpy(req_drafts).to(torch.int64).view(bs, -1),
                    ),
                    sampling_info=batch.sampling_info,
                    device=verify_input.retrieve_next_token.device,
                    barrier=None,
                )
            maybe_detect_nan(logits_output.next_token_logits, "verify: target model logits")
            maybe_detect_inf(logits_output.next_token_logits, "verify: target model logits")
            (predict, accept_lens, accept_index) = eagle_sample(
                verify_input, batch, logits_output, grammar_mask
            )
            with operations_nvtx_range("recue.writeback"):
                self._after_recue_verify(batch, logits_output, accept_index, accept_lens)
            new_seq_lens = batch.seq_lens + accept_lens
            commit_mamba_states_after_verify(
                self.target_worker, batch, accept_lens, accept_index, self.draft_token_num
            )
            accept_tokens = predict[accept_index].flatten()
            next_token_ids = accept_tokens
            num_correct_drafts_per_req = accept_lens - 1
            with operations_nvtx_range("recue.commit_kv"):
                move_accept_tokens_to_target_kvcache(
                    batch, accept_index, num_correct_drafts_per_req, self.token_to_kv_pool_allocator
                )
            if batch.return_logprob:
                compute_spec_logprobs(batch, logits_output, predict, accept_index=accept_index)
            if on_publish is not None:
                on_publish(new_seq_lens)
            self._update_ngram_corpus(batch)
            cur_rids = {req.rid for req in batch.reqs}
            departed_rids = self._prev_decode_rids - cur_rids
            if departed_rids:
                self.ngram_corpus.erase_match_state(list(departed_rids))
            self._prev_decode_rids = cur_rids
            batch.forward_mode = ForwardMode.DECODE
        else:
            capture_mode = self._recue_prefill_capture_mode(batch)
            batch_result = self.target_worker.forward_batch_generation(
                batch, capture_hidden_mode=capture_mode
            )
            (logits_output, predict, can_run_cuda_graph) = (
                batch_result.logits_output,
                batch_result.next_token_ids,
                batch_result.can_run_cuda_graph,
            )
            if capture_mode is not None:
                self._warm_prompt_tokenbin(batch, logits_output.hidden_states)
            new_seq_lens = batch.seq_lens.clone()
            accept_tokens = torch.zeros(
                bs, self.draft_token_num, dtype=torch.int32, device=self.device
            )
            accept_tokens[:, 0] = predict
            accept_tokens = accept_tokens.flatten()
            next_token_ids = predict
            if on_publish is not None:
                on_publish(new_seq_lens)
        next_draft_input = NgramVerifyInput(
            draft_token_num=self.draft_token_num,
            new_seq_lens=new_seq_lens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            can_run_cuda_graph=can_run_cuda_graph,
            accept_lens=accept_lens,
            new_seq_lens=new_seq_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
        )
