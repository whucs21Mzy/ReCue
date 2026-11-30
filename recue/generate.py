"""Single-request ReCue decoding."""

import time
from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoTokenizer

from recue.models.kv_cache import initialize_past_key_values

from .assets import load_assets
from .continuations import lookahead_chains
from .target import FusedTarget


def parents_of(draft_tree):
    """Recover one parent index per tree node; root has parent -1."""
    parents = [-1] * len(draft_tree.tree_candidates)
    for path in draft_tree.retrieve_indices:
        for parent, child in zip(path, path[1:]):
            parents[child] = parent
    assert all((parent >= 0 for parent in parents[1:]))
    return parents


def greedy_path(draft_tree, predictions, eos_token):
    """Select the longest verified path, retaining the first path on a tie."""
    best = None
    for candidate_path in draft_tree.retrieve_indices:
        path = list(candidate_path)
        accepted_count = 1
        for depth in range(1, len(path)):
            if draft_tree.tree_candidates[path[depth]] != predictions[path[depth - 1]]:
                break
            accepted_count += 1
        if best is None or accepted_count > len(best):
            best = path[:accepted_count]
    for depth, node_index in enumerate(best):
        if draft_tree.tree_candidates[node_index] == eos_token:
            return best[: depth + 1]
    return best


class ReCue:
    """Own the target model, accepted-prefix KV and request decoding loop.

    Draft supplies candidates. Automaton merges n-gram and Copy paths into
    a 64-node tree. The target alone decides which path can be committed.
    """

    def __init__(self, model, kv_capacity=4096):
        torch.backends.cuda.matmul.allow_tf32 = False
        self.assets = load_assets(model)
        if self.assets["key"] == "qwen3-vl-8b":
            from recue.models.configuration_qwen3_vl import Qwen3VLConfig

            AutoConfig.register("qwen3_vl", Qwen3VLConfig, exist_ok=True)
        config = AutoConfig.from_pretrained(model, local_files_only=True)
        config.base_model_tp_plan = {}
        config.text_config.base_model_tp_plan = {}
        if config.model_type == "qwen2_5_vl":
            from recue.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration as Target
        elif config.model_type == "qwen3_vl":
            from recue.models.qwen3_vl import Qwen3VLForConditionalGeneration as Target
        elif config.model_type == "llava_next":
            from recue.models.llava_next import LlavaNextForConditionalGeneration as Target
        else:
            raise ValueError("Unsupported target model: " + config.model_type)
        (self.base_model, loading_info) = Target.from_pretrained(
            model,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            local_files_only=True,
            output_loading_info=True,
        )
        if any(loading_info.values()):
            raise ValueError("Target weights did not load strictly: " + str(loading_info))
        self.base_model.eval()
        self.config = config
        self.llava = config.model_type == "llava_next"
        self.decoder = self.base_model.model.language_model
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=False)
        self.special_tokens = set(self.tokenizer.all_special_ids)
        self.device = torch.device("cuda:0")
        (self.kv, self.kv_data, self.cursors) = initialize_past_key_values(
            SimpleNamespace(config=config, model=self.decoder, dtype=torch.bfloat16),
            max_length=kv_capacity,
        )
        self.kv_capacity = self.kv_data[0].shape[-2]
        self.fusion = FusedTarget(self)
        text_limit = config.image_token_index if self.llava else 151643
        vision_end = config.image_token_index if self.llava else 151653
        from .draft import Draft

        self.draft = Draft(
            self.base_model.get_input_embeddings().weight,
            self.base_model.lm_head.weight,
            self.assets,
            text_limit=text_limit,
            vision_end=vision_end,
        )
        del self.assets["bank_data"]
        self.rope_delta = None

    @torch.inference_mode()
    def forward(self, input_ids, position_ids=None, model_inputs=None):
        """Run the real target; preserve the visual position offset after prefill."""
        model_inputs = {} if model_inputs is None else model_inputs
        if not self.llava:
            if "pixel_values" in model_inputs or "pixel_values_videos" in model_inputs:
                video_inputs = {}
                if "pixel_values_videos" in model_inputs:
                    video_inputs["video_grid_thw"] = model_inputs.get("video_grid_thw")
                    if self.config.model_type == "qwen2_5_vl":
                        video_inputs["second_per_grid_ts"] = model_inputs.get("second_per_grid_ts")
                (position_ids, self.rope_delta) = self.base_model.model.get_rope_index(
                    input_ids,
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    attention_mask=model_inputs.get("attention_mask"),
                    **video_inputs,
                )
            elif position_ids is not None and self.rope_delta is not None:
                position_ids = (position_ids + self.rope_delta).unsqueeze(0).expand(3, -1, -1)
        output = self.base_model.model(
            input_ids=input_ids, past_key_values=self.kv, position_ids=position_ids, **model_inputs
        )
        hidden_states = output[0][0]
        return (hidden_states, self.base_model.lm_head(output[0])[0])

    @torch.inference_mode()
    def generate(self, prepared, max_new_tokens=1024):
        """Generate with a fixed 64-node draft tree."""
        from recue.tree import Automaton

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        model_inputs = {
            key: value.to(self.device)
            for (key, value) in prepared.items()
            if not key.startswith("_")
        }
        input_ids = model_inputs.pop("input_ids")
        if input_ids.shape[0] != 1 or input_ids.shape[1] + max_new_tokens + 64 >= self.kv_capacity:
            raise ValueError("Requires BS1 and enough KV capacity for prompt+output+64")
        self.cursors.zero_()
        self.decoder.tree_mask = None
        self.rope_delta = None
        self.fusion.enabled = False
        start = time.perf_counter()
        position_ids = torch.arange(input_ids.shape[1], device=self.device)[None]
        (hidden_states, logits) = self.forward(input_ids, position_ids, model_inputs)
        copy_predictions = torch.cat(
            (logits.topk(8, -1).indices, logits.argmax(-1)[:, None]), -1
        ).tolist()
        prefix_tokens = input_ids[0].tolist()
        root_token = copy_predictions[-1][8]
        automaton = Automaton(10000)
        self.draft.seed(automaton, self.tokenizer.eos_token_id)
        automaton.set_pair_copy(True)
        automaton.update(prefix_tokens, [row[:8] for row in copy_predictions])
        automaton.update_pair_rows(
            prefix_tokens[:-1], prefix_tokens[1:], [row[:8] for row in copy_predictions[1:]]
        )
        for index in range(len(prefix_tokens) - 9):
            automaton.insert(prefix_tokens[index : index + 10])
        automaton.build()
        self.draft.prefill(prefix_tokens, hidden_states, logits, copy_predictions)
        del hidden_states, logits
        torch.cuda.synchronize()
        decode_start = time.perf_counter()
        self.fusion.enabled = True
        output_tokens = []
        accept_lengths = []
        tree_sizes = []
        while len(output_tokens) < max_new_tokens:
            self.draft.prepare_root(root_token, automaton)
            continuations = lookahead_chains(
                automaton, root_token, self.special_tokens, self.tokenizer.eos_token_id
            )
            draft_tree = automaton.retrieve(
                root_token, 64, False, continuations, context=prefix_tokens[-9:]
            )
            self.draft.restore_root(automaton)
            if len(draft_tree.tree_candidates) != 64:
                raise RuntimeError("Expected a complete 64-node tree")
            tree_tokens = torch.tensor(
                [draft_tree.tree_candidates], device=self.device, dtype=torch.long
            )
            parents = parents_of(draft_tree)
            self.decoder.tree_mask = torch.tensor(
                draft_tree.attn_mask, device=self.device, dtype=torch.long
            )[None, None]
            position_ids = torch.tensor(
                [draft_tree.position_ids], device=self.device, dtype=torch.long
            ) + len(prefix_tokens)
            (hidden_states, logits) = self.forward(tree_tokens, position_ids)
            copy_indices = logits.topk(8, -1).indices
            copy_predictions = torch.cat((copy_indices, logits.argmax(-1)[:, None]), -1).tolist()
            pair_log_probs = logits.gather(-1, copy_indices).double().log_softmax(-1).tolist()
            predictions = [row[8] for row in copy_predictions]
            accepted_path = greedy_path(draft_tree, predictions, self.tokenizer.eos_token_id)
            accepted_tokens = [draft_tree.tree_candidates[index] for index in accepted_path]
            prefix_length = len(prefix_tokens)
            accepted_count = len(accepted_path)
            if accepted_path != list(range(accepted_count)):
                accepted_indices = torch.tensor(
                    [prefix_length + index for index in accepted_path],
                    device=self.device,
                    dtype=torch.long,
                )
                for kv_storage in self.kv_data:
                    kv_storage[..., prefix_length : prefix_length + accepted_count, :].copy_(
                        kv_storage.index_select(-2, accepted_indices)
                    )
            self.cursors.fill_(prefix_length + accepted_count)
            self.draft.commit(
                tree_tokens,
                draft_tree.tree_candidates,
                parents,
                accepted_path,
                hidden_states,
                logits,
                copy_predictions,
            )
            prefix_tokens.extend(accepted_tokens)
            output_tokens.extend(accepted_tokens)
            automaton.update(draft_tree.tree_candidates, [row[:8] for row in copy_predictions])
            previous = [
                prefix_tokens[prefix_length - 1]
                if parent < 0
                else draft_tree.tree_candidates[parent]
                for parent in parents
            ]
            automaton.update_pair_rows(
                previous,
                draft_tree.tree_candidates,
                [row[:8] for row in copy_predictions],
                pair_log_probs,
            )
            for index in range(accepted_count):
                if len(prefix_tokens) < 10 + index:
                    break
                automaton.insert(
                    prefix_tokens[len(prefix_tokens) - 10 - index : len(prefix_tokens) - index]
                )
            if accepted_count > 1:
                automaton.trans_tokens(accepted_tokens[1:])
            root_token = predictions[accepted_path[-1]]
            accept_lengths.append(accepted_count)
            tree_sizes.append(64)
            if accepted_tokens[-1] == self.tokenizer.eos_token_id:
                break
        torch.cuda.synchronize()
        end = time.perf_counter()
        self.fusion.enabled = False
        return dict(
            output_ids=output_tokens[:max_new_tokens],
            accept_lengths=accept_lengths,
            tree_sizes=tree_sizes,
            rounds=len(accept_lengths),
            processed_tokens=len(output_tokens),
            predictor_calls=self.draft.head_calls,
            history_hits=int(self.draft.history_hits),
            prefill_seconds=decode_start - start,
            decode_seconds=end - decode_start,
            decode_tok_s=len(output_tokens[:max_new_tokens]) / (end - decode_start),
            mat=len(output_tokens[:max_new_tokens]) / len(accept_lengths),
        )
