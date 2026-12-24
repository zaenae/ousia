"""TinyLoRA (Morris et al., 2026): W' = W + U S (sum_i v_i P_i) V^T

U, S, V come from a rank-r SVD of the frozen weight, P is a fixed random tensor,
and v (u numbers) is the only thing that trains. With tie=True every adapted
layer shares one v, so the whole model trains exactly u parameters.
"""
import os

import torch
from torch import nn

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def top_svd(weight, rank):
    """Exact top-r singular vectors. A full svd is very slow on gpu, so take the
    eigenvectors of the smaller gram matrix (W W^T or W^T W) instead."""
    w = weight.detach().float()
    tall = w.shape[0] > w.shape[1]
    gram = w.T @ w if tall else w @ w.T              # fast on gpu
    vals, vecs = torch.linalg.eigh(gram.cpu().double())  # ascending, float64 on cpu
    vecs = vecs[:, -rank:].flip(-1).float().to(w.device)
    S = vals[-rank:].flip(-1).clamp(min=0).sqrt().float().to(w.device)
    if tall:
        U, Vh = (w @ vecs) / S, vecs.T
    else:
        U, Vh = vecs, (vecs.T @ w) / S[:, None]
    return U.contiguous(), S.contiguous(), Vh.contiguous()


class TinyLoRALinear(nn.Module):
    def __init__(self, base, v, rank, gen, svd=None):
        super().__init__()
        self.base = base
        self.v = v
        device = base.weight.device
        U, S, Vh = svd if svd is not None else top_svd(base.weight, rank)
        self.register_buffer("U", U.to(device))
        self.register_buffer("S", S.to(device))
        self.register_buffer("Vh", Vh.to(device))
        u = v.numel()
        P = torch.randn(u, rank, rank, generator=gen) / u ** 0.5
        self.register_buffer("P", P.to(device))

    def forward(self, x):
        R = torch.einsum("u,urs->rs", self.v, self.P)
        h = x @ self.Vh.T.to(x.dtype)          # into the r top singular directions
        h = h @ R.T.to(x.dtype) * self.S.to(x.dtype)
        return self.base(x) + h @ self.U.T.to(x.dtype)


def add_tinylora(model, u=13, rank=2, tie=True, seed=1234, cache=None):
    """Freeze the model, wrap every attention and mlp projection, return the trainable vectors.

    cache: optional file to keep the svds in, they only depend on the model and the rank
    """
    for p in model.parameters():
        p.requires_grad_(False)
    svds = torch.load(cache) if cache and os.path.exists(cache) else {}
    gen = torch.Generator().manual_seed(seed)  # same P for every run, only v is learned
    device = next(model.parameters()).device
    shared = nn.Parameter(torch.zeros(u, device=device))
    vectors = [shared] if tie else []
    for i, layer in enumerate(model.model.layers):
        for block in (layer.self_attn, layer.mlp):
            for name in TARGETS:
                if hasattr(block, name):
                    key = f"{i}.{name}"
                    if key not in svds:
                        svds[key] = tuple(t.cpu() for t in top_svd(getattr(block, name).weight, rank))
                    v = shared if tie else nn.Parameter(torch.zeros(u, device=device))
                    if not tie:
                        vectors.append(v)
                    setattr(block, name, TinyLoRALinear(getattr(block, name), v, rank, gen, svds[key]))
    if cache and not os.path.exists(cache):
        tmp = f"{cache}.{os.getpid()}.tmp"
        torch.save(svds, tmp)
        os.replace(tmp, cache)
    for i, v in enumerate(vectors):
        model.register_parameter(f"tinylora_v{i}", v)
    return vectors
