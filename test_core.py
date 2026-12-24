import json

import torch
from torch import nn

from data import load_split, make_split, TRAIN_LAYOUTS
from score import reward, score
from tinylora import add_tinylora, TinyLoRALinear


def test_splits_are_fixed_and_distinct():
    a = make_split(20, TRAIN_LAYOUTS, 7)
    b = make_split(20, TRAIN_LAYOUTS, 7)
    assert a == b
    seen = set()
    for name in ["train", "val", "test_seen", "test_unseen"]:
        texts = {d["text"] for d in load_split(name)}
        assert not texts & seen
        seen |= texts


def test_scores_split_format_from_skill():
    truth = {"seller": "Acme Tools Ltd", "buyer": "Kestrel Foods GmbH", "invoice_date": "2026-03-04",
             "due_date": "2026-04-03", "total_due": 1176.0, "currency": "GBP"}
    sloppy = 'Sure! {"seller": "acme tools", "buyer": "Kestrel Foods", "invoice_date": "4 March 2026", ' \
             '"due_date": "2026-04-03", "total_due": "1,176.00", "currency": "£"}'
    assert score(sloppy, truth)["format"] == 0 and score(sloppy, truth)["skill"] == 1
    assert reward(sloppy, truth) == 0
    assert reward(json.dumps(truth), truth) == 1


def toy_layer():
    layer = nn.Module()
    layer.self_attn, layer.mlp = nn.Module(), nn.Module()
    for n in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        setattr(layer.self_attn, n, nn.Linear(16, 16, bias=False))
    layer.mlp.gate_proj = nn.Linear(16, 32, bias=False)
    layer.mlp.up_proj = nn.Linear(16, 32, bias=False)
    layer.mlp.down_proj = nn.Linear(32, 16, bias=False)
    return layer


class Toy(nn.Module):
    # just enough of a transformer for add_tinylora to walk: 2 layers, 7 projections each
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([toy_layer(), toy_layer()])


def test_tinylora_counts_and_starts_as_identity():
    torch.manual_seed(0)
    m = Toy()
    q = m.model.layers[0].self_attn.q_proj
    x = torch.randn(3, 16)
    before = q(x)
    add_tinylora(m, u=13, tie=True)
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 13
    wrapped = m.model.layers[0].self_attn.q_proj
    assert isinstance(wrapped, TinyLoRALinear)
    assert torch.allclose(wrapped(x), before)  # v starts at zero
    m2 = Toy()
    add_tinylora(m2, u=13, tie=False)
    assert sum(p.numel() for p in m2.parameters() if p.requires_grad) == 13 * 14


def test_tinylora_update_is_rank_limited():
    torch.manual_seed(0)
    m = Toy()
    add_tinylora(m, u=4, rank=2, tie=True)
    with torch.no_grad():
        m.tinylora_v0.normal_()
    q = m.model.layers[0].self_attn.q_proj
    eye = torch.eye(16)
    delta = q(eye) - q.base(eye)
    assert torch.linalg.matrix_rank(delta) <= 2


def test_svd_cache_gives_the_same_layers(tmp_path):
    torch.manual_seed(0)
    a, b = Toy(), Toy()
    b.load_state_dict(a.state_dict())
    cache = str(tmp_path / "svd.pt")
    add_tinylora(a, u=4, cache=cache)   # computes and saves
    add_tinylora(b, u=4, cache=cache)   # loads
    for x, y in zip(a.buffers(), b.buffers()):
        assert torch.allclose(x, y)


def test_nan_logits_stop_sampling():
    import pytest
    from train import FailOnNan
    ok = torch.zeros(2, 5)
    assert FailOnNan()(None, ok) is ok
    with pytest.raises(FloatingPointError):
        FailOnNan()(None, torch.tensor([[0.0, float("nan")]]))


def test_top_svd_matches_full_svd():
    from tinylora import top_svd
    torch.manual_seed(0)
    for shape in [(64, 64), (32, 96), (96, 32)]:
        w = torch.randn(shape)
        U, S, Vh = torch.linalg.svd(w, full_matrices=False)
        u, s, vh = top_svd(w, 2)
        assert torch.allclose(s, S[:2], atol=1e-4)
        assert torch.allclose(u @ torch.diag(s) @ vh, U[:, :2] @ torch.diag(S[:2]) @ Vh[:2], atol=1e-4)


def test_lora_counts_and_starts_as_identity():
    from lora import add_lora, LoRALinear
    torch.manual_seed(0)
    m = Toy()
    x = torch.randn(3, 16)
    q_before = m.model.layers[0].self_attn.q_proj(x)
    add_lora(m, r=2)
    # per layer: 4 attention (16+16) + gate, up (16+32) + down (32+16), times r=2, times 2 layers
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 2 * 2 * (4 * 32 + 3 * 48)
    assert isinstance(m.model.layers[0].self_attn.q_proj, LoRALinear)
    assert torch.allclose(m.model.layers[0].self_attn.q_proj(x), q_before)
