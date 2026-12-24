"""Plain LoRA (Hu et al., 2021): W' = W + (alpha / r) B A, with B starting at zero."""
import math

import torch
from torch import nn

from tinylora import TARGETS


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        device = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # same init as peft
        self.scale = alpha / r

    def forward(self, x):
        h = x @ self.A.T.to(x.dtype)
        return self.base(x) + h @ self.B.T.to(x.dtype) * self.scale


def add_lora(model, r, alpha=32):
    """Freeze the model and put a rank-r LoRA on every attention and mlp projection."""
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        for block in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                if hasattr(block, name):
                    setattr(block, name, LoRALinear(getattr(block, name), r, alpha))
