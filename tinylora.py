"""TinyLoRA (Morris et al., 2026): W' = W + U S (sum_i v_i P_i) V^T

U, S, V come from a rank-r SVD of the frozen weight, P is a fixed random tensor,
and v (u numbers) is the only thing that trains. With tie=True every adapted
layer shares one v, so the whole model trains exactly u parameters.
"""
import torch
from torch import nn

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class TinyLoRALinear(nn.Module):
    def __init__(self, base, v, rank, gen):
        super().__init__()
        self.base = base
        self.v = v
        w = base.weight.detach().float()
        U, S, Vh = torch.linalg.svd(w, full_matrices=False)
        self.register_buffer("U", U[:, :rank].contiguous())
        self.register_buffer("S", S[:rank].contiguous())
        self.register_buffer("Vh", Vh[:rank].contiguous())
        u = v.numel()
        P = torch.randn(u, rank, rank, generator=gen) / u ** 0.5
        self.register_buffer("P", P.to(w.device))

    def forward(self, x):
        R = torch.einsum("u,urs->rs", self.v, self.P)
        h = x @ self.Vh.T.to(x.dtype)          # into the r top singular directions
        h = h @ R.T.to(x.dtype) * self.S.to(x.dtype)
        return self.base(x) + h @ self.U.T.to(x.dtype)


def add_tinylora(model, u=13, rank=2, tie=True, seed=1234):
    """Freeze the model, wrap every attention and mlp projection, return the trainable vectors."""
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)  # same P for every run, only v is learned
    device = next(model.parameters()).device
    shared = nn.Parameter(torch.zeros(u, device=device))
    vectors = [shared] if tie else []
    for layer in model.model.layers:
        for block in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                if hasattr(block, name):
                    v = shared if tie else nn.Parameter(torch.zeros(u, device=device))
                    if not tie:
                        vectors.append(v)
                    setattr(block, name, TinyLoRALinear(getattr(block, name), v, rank, gen))
    for i, v in enumerate(vectors):
        model.register_parameter(f"tinylora_v{i}", v)
    return vectors
