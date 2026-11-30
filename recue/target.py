"""Fused target projections for fixed-budget tree verification."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def rms_norm(x, w, out, H: tl.constexpr, D: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, D)
    value = tl.load(x + row * H + d, d < H, 0).to(tl.float32)
    variance = tl.sum(value * value, 0) / H
    normalized = (value * tl.rsqrt(variance + EPS)).to(out.dtype.element_ty).to(tl.float32)
    weight = tl.load(w + d, d < H, 0).to(tl.float32)
    tl.store(out + row * H + d, normalized * weight, d < H)


@triton.jit
def silu_multiply(x, out, WIDTH: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = index // WIDTH
    col = index % WIDTH
    gate = tl.load(x + row * WIDTH * 2 + col, index < N, 0).to(tl.float32)
    up = tl.load(x + row * WIDTH * 2 + WIDTH + col, index < N, 0).to(tl.float32)
    activated = (gate * tl.sigmoid(gate)).to(out.dtype.element_ty).to(tl.float32)
    tl.store(out + index, activated * up, index < N)


class FusedTarget:
    def __init__(self, model):
        self.enabled = False
        self.model = model
        with torch.inference_mode():
            for layer in model.decoder.layers:
                self.attention(layer.self_attn)
                self.mlp(layer.mlp)
            for module in model.decoder.modules():
                if type(module).__name__ == "Qwen2RMSNorm":
                    self.norm(module)

    def pack(self, modules):
        sizes = [module.weight.shape[0] for module in modules]
        weight = torch.cat([module.weight for module in modules], 0)
        biases = [module.bias for module in modules]
        bias = torch.cat(biases, 0) if all((b is not None for b in biases)) else None
        offset = 0
        for module, size in zip(modules, sizes):
            module.weight = torch.nn.Parameter(weight[offset : offset + size], requires_grad=False)
            if bias is not None:
                module.bias = torch.nn.Parameter(bias[offset : offset + size], requires_grad=False)
            offset += size
        return (weight, bias, sizes)

    def attention(self, attention):
        (q, k, v) = (attention.q_proj, attention.k_proj, attention.v_proj)
        (weight, bias, sizes) = self.pack((q, k, v))
        (original_q, original_k, original_v) = (q.forward, k.forward, v.forward)
        cache = [None]

        def query(x):
            if not self.enabled:
                return original_q(x)
            cache[0] = F.linear(x, weight, bias).split(sizes, -1)
            return cache[0][0]

        def key(x):
            if not self.enabled:
                return original_k(x)
            return cache[0][1]

        def value(x):
            if not self.enabled:
                return original_v(x)
            result = cache[0][2]
            cache[0] = None
            return result

        (q.forward, k.forward, v.forward) = (query, key, value)

    def mlp(self, module):
        (weight, bias, sizes) = self.pack((module.gate_proj, module.up_proj))
        original = module.forward

        def forward(x):
            if not self.enabled:
                return original(x)
            intermediate = sizes[0]
            activated = torch.empty((*x.shape[:-1], intermediate), device=x.device, dtype=x.dtype)
            combined = F.linear(x, weight, bias)
            silu_multiply[triton.cdiv(activated.numel(), 256),](
                combined,
                activated,
                WIDTH=intermediate,
                N=activated.numel(),
                BLOCK=256,
                enable_fp_fusion=False,
            )
            return module.down_proj(activated)

        module.forward = forward

    def norm(self, module):
        original = module.forward

        def forward(x):
            if not self.enabled:
                return original(x)
            out = torch.empty_like(x)
            h = x.shape[-1]
            rms_norm[x.numel() // h,](
                x,
                module.weight,
                out,
                H=h,
                D=triton.next_power_of_2(h),
                EPS=module.variance_epsilon,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return out

        module.forward = forward
