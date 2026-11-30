"""Preallocated, single-request target KV storage."""

import torch


class KVCache:
    def __init__(self, data, current_length):
        self.data = data
        self.current_length = current_length

    @property
    def shape(self):
        return (*self.data.shape[:2], int(self.current_length), self.data.shape[3])

    def copy(self, indices, prev_length, dim=2):
        selected = self.data.index_select(dim, indices)
        self.data.narrow(dim, prev_length, selected.shape[dim]).copy_(selected, non_blocking=True)
        self.current_length.fill_(prev_length + selected.shape[dim])

    def cat(self, tensor, dim=2):
        self.data.narrow(dim, int(self.current_length), tensor.shape[dim]).copy_(tensor)
        self.current_length.add_(tensor.shape[dim])
        return self.data.narrow(dim, 0, int(self.current_length))


def initialize_past_key_values(model, max_length=4096):
    config = getattr(model.config, "text_config", model.config)
    capacity = min(config.max_position_embeddings, max_length)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    device = model.model.layers[0].self_attn.q_proj.weight.device
    storage = torch.zeros(
        2 * config.num_hidden_layers,
        1,
        config.num_key_value_heads,
        capacity,
        head_dim,
        device=device,
        dtype=model.dtype,
    )
    lengths = torch.zeros(2 * config.num_hidden_layers, dtype=torch.long, device="cpu")
    layers = [
        [KVCache(storage[2 * i + j], lengths[2 * i + j]) for j in range(2)]
        for i in range(config.num_hidden_layers)
    ]
    return layers, [storage], lengths
