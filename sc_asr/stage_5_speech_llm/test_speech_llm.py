"""
Checks of the parts that would fail silently. Needs no downloads and no GPU.
Run: python -m pytest sc_asr/stage_5_speech_llm
"""

import torch

from . import bridge as B
from .compare_layers import edits
from .features import limit_hours
from .train import batches


def ridge(d_in=16, d=8, n=2000, lam=1e-3):
    torch.manual_seed(0)
    w = torch.randn(d_in, d)
    sums = B.RidgeSums(d_in, d, [0, 3])
    for _ in range(4):
        x = torch.randn(n // 4, d_in) + 2
        sums.add(x, {0: x @ w + 1, 3: x @ (2 * w) - 1})
    return w, sums.solve(lam)


def test_ridge_recovers_a_linear_map_per_layer():
    w, r = ridge()
    x = torch.randn(5, 16)
    for layer, want in ((0, x @ w + 1), (3, x @ (2 * w) - 1)):
        got = (x - r[layer]["x_mean"]) @ r[layer]["W"] + r[layer]["y_mean"]
        assert torch.allclose(got, want, atol=1e-3)


def test_bridge_starts_as_the_ridge_map():
    _, r = ridge()
    net = B.Bridge(d_in=16, d_hidden=16, d_llm=8, n_heads=2).eval()
    net.load_ridge(r[3])
    x = torch.randn(1, 8, 16)
    y, k = net(x, torch.tensor([8]))
    want = (x[0].view(2, 4, 16).mean(1) - r[3]["x_mean"]) @ r[3]["W"] + r[3]["y_mean"]
    assert k.tolist() == [2] and torch.allclose(y[0], B.rescale(want, r[3]["norm"]), atol=1e-4)


def test_bridge_output_does_not_depend_on_the_batch():
    _, r = ridge()
    net = B.Bridge(d_in=16, d_hidden=16, d_llm=8, n_heads=2).eval()
    net.load_ridge(r[3])
    torch.nn.init.normal_(net.out_proj.weight)
    a, b = torch.randn(10, 16), torch.randn(37, 16)
    alone, k = net(a[None], torch.tensor([10]))
    both, _ = net(torch.nn.utils.rnn.pad_sequence([a, b], batch_first=True), torch.tensor([10, 37]))
    assert torch.allclose(alone[0], both[0, :k[0]], atol=1e-5)


def test_pool_covers_every_frame_and_short_clips():
    x = torch.arange(6.0)[:, None]
    assert B.pool(x, 3)[:, 0].tolist() == [0.5, 2.5, 4.5]
    assert B.pool(x[:2], 5).shape == (5, 1)


def test_edits():
    assert edits("a b c".split(), "a x c d".split()) == (1, 0, 1)
    assert edits("a b c".split(), []) == (0, 3, 0)


def test_batches_and_subsets_are_repeatable():
    class F:
        rows = [{"frames": i % 7} for i in range(50)]
        def __len__(self):
            return 50
    assert batches(F(), 8, 20, 1) == batches(F(), 8, 20, 1) and len(batches(F(), 8, 20, 1)) == 20
    rows = [{"duration": 36.0, "i": i} for i in range(1000)]
    assert limit_hours(rows, 1) == limit_hours(rows, 1) and len(limit_hours(rows, 1)) == 100
