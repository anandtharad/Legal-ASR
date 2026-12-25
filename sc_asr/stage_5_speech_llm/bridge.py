"""
The trained part of the speech LLM: turns Whisper encoder frames (50 Hz) into one vector per 80 ms, in the space
of the LLM's hidden states before layer L. Everything else (Whisper, the LLM) is frozen.
Architecture and parameter names follow L3Voice (github.com/aswincsekar/l3-voice, MIT), so its released
checkpoint loads here unchanged. `Ridge` is the closed-form linear map that the bridge starts from.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LAMBDAS = (1e1, 1e2, 1e3, 1e4)      # ridge penalties tried; dev cosine picks one per layer


def pool(frames, k):
    """[T, D] -> [k, D]: the mean of k equal-width bins."""
    t = frames.shape[0]
    edges = [i * t / k for i in range(k + 1)]
    rows = []
    for a, b in zip(edges, edges[1:]):
        a = min(int(a), t - 1)
        rows.append(frames[a:max(a + 1, min(t, math.ceil(b)))].mean(0))
    return torch.stack(rows)


class RidgeSums:
    """Running sums for one ridge regression per LLM layer; the inputs, and so Sxx, are shared by all layers."""

    def __init__(self, d_in, d_llm, layers):
        self.layers, self.n = list(layers), 0
        self.sxx = torch.zeros(d_in, d_in, dtype=torch.float64)
        self.sx = torch.zeros(d_in, dtype=torch.float64)
        self.sxy = {l: torch.zeros(d_in, d_llm, dtype=torch.float64) for l in self.layers}
        self.sy = {l: torch.zeros(d_llm, dtype=torch.float64) for l in self.layers}
        self.norm = {l: 0.0 for l in self.layers}

    def add(self, x, ys):
        """x: [k, d_in] pooled audio; ys: {layer: [k, d_llm]} text hidden states."""
        x = x.double().cpu()
        self.n += len(x)
        self.sxx += x.T @ x
        self.sx += x.sum(0)
        for l in self.layers:
            y = ys[l].double().cpu()
            self.sxy[l] += x.T @ y
            self.sy[l] += y.sum(0)
            self.norm[l] += y.norm(dim=-1).sum().item()

    def solve(self, lam):
        """{layer: {"W", "x_mean", "y_mean", "norm"}} for one penalty."""
        xm = self.sx / self.n
        a = self.sxx - self.n * torch.outer(xm, xm) + lam * torch.eye(len(xm), dtype=torch.float64)
        chol = torch.linalg.cholesky(a)
        out = {}
        for l in self.layers:
            ym = self.sy[l] / self.n
            w = torch.cholesky_solve(self.sxy[l] - self.n * torch.outer(xm, ym), chol)
            out[l] = {"W": w.float(), "x_mean": xm.float(), "y_mean": ym.float(), "norm": self.norm[l] / self.n}
        return out


def rescale(y, norm):
    """Give every vector the length the LLM is used to at this layer (ridge shrinks them)."""
    return y * (norm / (y.norm(dim=-1, keepdim=True) + 1e-6))


class Bridge(nn.Module):
    """50 Hz -> 12.5 Hz convolutions + a small position-free Transformer, added to the frozen ridge map."""

    def __init__(self, d_in=2560, d_hidden=768, d_llm=2560, n_layers=2, n_heads=8, use_ridge_skip=True):
        super().__init__()
        self.config = {"d_in": d_in, "d_hidden": d_hidden, "d_llm": d_llm, "n_layers": n_layers,
                       "n_heads": n_heads, "use_ridge_skip": use_ridge_skip}
        self.use_ridge_skip = use_ridge_skip
        self.register_buffer("x_mean", torch.zeros(1, d_in))
        self.register_buffer("y_mean", torch.zeros(1, d_llm))
        self.register_buffer("W_ridge", torch.zeros(d_in, d_llm))
        self.log_norm_scale = nn.Parameter(torch.tensor(0.0))
        self.in_norm = nn.LayerNorm(d_in)
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.ds1 = nn.Conv1d(d_hidden, d_hidden, 5, stride=2, padding=2, groups=8)
        self.ds1_pw, self.ds1_ln = nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden)
        self.ds2 = nn.Conv1d(d_hidden, d_hidden, 5, stride=2, padding=2, groups=8)
        self.ds2_pw, self.ds2_ln = nn.Linear(d_hidden, d_hidden), nn.LayerNorm(d_hidden)
        layer = nn.TransformerEncoderLayer(d_hidden, n_heads, d_hidden * 3, dropout=0.05, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_hidden)
        self.out_proj = nn.Linear(d_hidden, d_llm)
        if use_ridge_skip:                          # start as exactly the ridge map
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)

    @torch.no_grad()
    def load_ridge(self, ridge):
        """Set the output length (always) and the frozen linear map (when the skip is on)."""
        self.log_norm_scale.fill_(math.log(ridge["norm"]))
        if self.use_ridge_skip:
            self.W_ridge.copy_(ridge["W"])
            self.x_mean.copy_(ridge["x_mean"])
            self.y_mean.copy_(ridge["y_mean"])

    def forward(self, x, lengths):
        """x [B, T, d_in], frames per clip [B] -> vectors [B, K, d_llm], vectors per clip [B] (K = T / 4)."""
        b, t, d = x.shape
        x = F.pad(x, (0, 0, 0, -t % 4))
        k = x.shape[1] // 4
        k_len = ((lengths + 3) // 4).clamp(1, k)
        # Zero the padding after every step: the convolutions reach across a clip's end, and without this a clip's
        # result would depend on what it is batched with.
        def mask(n, lens):
            return (torch.arange(n, device=x.device)[None] < lens[:, None])[..., None]
        h = F.gelu(self.in_proj(self.in_norm(x))) * mask(x.shape[1], 4 * k_len)
        h = self.ds1(h.transpose(1, 2)).transpose(1, 2)
        h = self.ds1_ln(F.gelu(self.ds1_pw(h))) * mask(h.shape[1], 2 * k_len)
        h = self.ds2(h.transpose(1, 2)).transpose(1, 2)
        h = self.ds2_ln(F.gelu(self.ds2_pw(h)))
        h = self.encoder(h, src_key_padding_mask=~mask(k, k_len)[..., 0])
        y = self.out_proj(self.out_norm(h))
        if self.use_ridge_skip:
            y = y + (x.view(b, k, 4, d).mean(2) - self.x_mean) @ self.W_ridge + self.y_mean
        return rescale(y, self.log_norm_scale.exp().clamp(0.05, 200.0)), k_len


class RidgeOnly(nn.Module):
    """The ridge map alone, no training: one vector per `frames_per_token` frames (the paper's Stage 1)."""

    def __init__(self, ridge, frames_per_token):
        super().__init__()
        self.r, self.fpt = ridge, frames_per_token

    def forward(self, x, lengths):
        ks = [max(3, round(int(n) / self.fpt)) for n in lengths]
        out = x.new_zeros(len(ks), max(ks), self.r["W"].shape[1])
        for i, (n, k) in enumerate(zip(lengths, ks)):
            y = (pool(x[i, :n], k) - self.r["x_mean"].to(x)) @ self.r["W"].to(x) + self.r["y_mean"].to(x)
            out[i, :k] = rescale(y, self.r["norm"])
        return out, torch.tensor(ks, device=x.device)


def save(path, bridge, layer, llm, **extra):
    torch.save({"config": {**bridge.config, "patch_layer": layer, "llm": llm, **extra},
                "state_dict": bridge.state_dict()}, path)


def load(path):
    """(bridge, config) from a checkpoint of this stage or L3Voice's l3voice_4b_pt.pt."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    bridge = Bridge(**{k: cfg[k] for k in ("d_in", "d_hidden", "d_llm", "n_layers", "n_heads", "use_ridge_skip")})
    bridge.load_state_dict(ckpt["state_dict"])
    return bridge.eval(), cfg
