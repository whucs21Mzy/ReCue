"""Residual post-root state predictor."""

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn


class RootHead(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.down = nn.Linear(2 * hidden, width)
        self.up = nn.Linear(width, hidden)

    def forward(self, features, context_state):
        correction = self.up(torch.nn.functional.silu(self.down(features.float())))
        return (context_state.float() + correction).bfloat16()

    @classmethod
    def load(cls, path, device):
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            metadata = checkpoint.metadata()
        head = cls(int(metadata["hidden_size"]), int(metadata["bottleneck_width"]))
        head.load_state_dict(load_file(path), strict=True)
        return head.to(device).eval().requires_grad_(False)
