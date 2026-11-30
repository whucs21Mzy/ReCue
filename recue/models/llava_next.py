"""LLaVA-NeXT with preallocated KV storage and tree attention."""

import torch
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import LlamaModel
from transformers.models.llava_next.modeling_llava_next import (
    LlavaNextForConditionalGeneration as HFLlavaNextForConditionalGeneration,
)


class ReCueKVCache(Cache):
    def __init__(self, layers):
        super().__init__(layers=layers)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        key, value = self.layers[layer_idx]
        return key.cat(key_states, dim=2), value.cat(value_states, dim=2)

    def get_seq_length(self, layer_idx=0):
        return int(self.layers[layer_idx][0].current_length)

    def get_max_cache_shape(self):
        return None

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.get_seq_length(layer_idx) + cache_position.shape[0], 0

    @property
    def is_compileable(self):
        return False

    @property
    def is_sliding(self):
        return [False] * len(self.layers)


class ReCueLlamaModel(LlamaModel):
    def forward(
        self,
        input_ids=None,
        *,
        inputs_embeds=None,
        past_key_values=None,
        attention_mask=None,
        **kwargs,
    ):
        if isinstance(past_key_values, (tuple, list)):
            past_key_values = ReCueKVCache(past_key_values)
        tree = getattr(self, "tree_mask", None)
        if tree is not None:
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
                input_ids = None
            count = inputs_embeds.shape[1]
            prefix = past_key_values.get_seq_length() if past_key_values is not None else 0
            if tuple(tree.shape) != (1, 1, count, count) or inputs_embeds.shape[0] != 1:
                raise ValueError("The tree mask must cover the entire verification tree")
            attention_mask = inputs_embeds.new_zeros((1, 1, count, prefix + count))
            attention_mask[..., prefix:] = torch.zeros_like(
                tree, dtype=inputs_embeds.dtype
            ).masked_fill(tree == 0, torch.finfo(inputs_embeds.dtype).min)
        return super().forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            **kwargs,
        )


class LlavaNextForConditionalGeneration(HFLlavaNextForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        self.model.language_model = ReCueLlamaModel(config.text_config)
