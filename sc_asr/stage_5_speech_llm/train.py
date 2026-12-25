"""
Trains the bridge for one injection layer, on transcription. Runs for different layers differ only in --layer: same
clips in the same order, same starting weights, same number of steps, each with its own layer's ridge map.
Keeps the checkpoint with the lowest dev loss.
Run: python -m sc_asr.stage_5_speech_llm.train ~/sc_asr_data/features/{train,dev} runs/speech_llm --layer 3
"""

import json
import math
import random
import time
from pathlib import Path

import torch

from . import bridge as B
from .features import Features
from .speech_llm import LLM, SpeechLLM, device


def batches(feats, size, steps, seed):
    """`steps` batches of similar-length clips. Depends only on the data, size and seed, never on the layer."""
    rng, out = random.Random(seed), []
    while len(out) < steps:
        order = list(range(len(feats)))
        rng.shuffle(order)
        epoch = []
        for s in range(0, len(order), size * 32):
            chunk = sorted(order[s:s + size * 32], key=lambda i: feats.rows[i]["frames"])
            epoch += [chunk[j:j + size] for j in range(0, len(chunk), size)]
        rng.shuffle(epoch)
        out += epoch
    return out[:steps]


def time_mask(x, lengths, n, gen, width=0.05):
    """SpecAugment's time masks on the stored frames: n stretches of up to 5% of the clip become zero."""
    for i, t in enumerate(lengths.tolist()):
        for _ in range(n):
            w = int(torch.randint(0, int(t * width) + 1, (1,), generator=gen))
            s = int(torch.randint(0, t - w + 1, (1,), generator=gen))
            x[i, s:s + w] = 0
    return x


def train(train_f, dev_f, llm, ridge, layer, out, steps, batch=8, lr=1.5e-4, kl=False, ridge_skip=True,
          masks=2, evals=8, dev_clips=128, seed=42, name=None, init=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = name or f"L{layer}"
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    if init:
        net, cfg = B.load(init)
        if cfg["patch_layer"] != layer:
            raise SystemExit(f"{init} was trained for layer {cfg['patch_layer']}, not {layer}")
    else:
        net = B.Bridge(d_in=train_f.d, d_llm=llm.d, use_ridge_skip=ridge_skip)
        net.load_ridge(ridge)
    net.to(device()).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    warm = max(1, min(120, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.05 + 0.475 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    step_dev = max(1, len(dev_f) // dev_clips)
    dev_idx = sorted(range(0, len(dev_f), step_dev), key=lambda i: dev_f.rows[i]["frames"])[:dev_clips]

    def forward(feats, idx, use_kl, augment):
        x, n, texts = feats.batch(idx)
        if augment and masks:
            x = time_mask(x, n, masks, gen)
        with torch.autocast(device(), dtype=torch.bfloat16):
            v, k = net(x.to(device()), n.to(device()))
            return llm.loss(v, k, texts, layer, kl=use_kl)

    @torch.no_grad()
    def dev_loss():
        net.eval()
        parts = [dev_idx[s:s + batch] for s in range(0, len(dev_idx), batch)]
        total = sum(forward(dev_f, p, False, False).item() * len(p) for p in parts) / len(dev_idx)
        net.train()
        return total

    log, best, recent, t0 = open(out / f"{name}.log.jsonl", "w"), math.inf, [], time.time()
    for s, idx in enumerate(batches(train_f, batch, steps, seed), 1):
        loss = forward(train_f, idx, kl, True)
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {loss.item()} at step {s}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        recent.append(loss.item())
        if s % max(1, steps // evals) == 0 or s == steps:
            row = {"step": s, "train_loss": round(sum(recent) / len(recent), 4), "dev_ce": round(dev_loss(), 4),
                   "minutes": round((time.time() - t0) / 60, 1)}
            recent = []
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(name, json.dumps(row), flush=True)
            if row["dev_ce"] < best:
                best = row["dev_ce"]
                B.save(out / f"{name}.pt", net, layer, llm.name, step=s, dev_ce=best, steps=steps, batch=batch,
                       lr=lr, kl=kl, seed=seed)
    log.close()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Train the audio bridge for one injection layer.")
    p.add_argument("train", help="features folder")
    p.add_argument("dev", help="features folder")
    p.add_argument("out", help="folder with ridge_L<layer>.pt; checkpoints go here too")
    p.add_argument("--layer", type=int, nargs="+", required=True, help="one or more layers, trained one after another")
    p.add_argument("--llm", default=LLM)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--kl", action="store_true", help="add the paper's text-teacher distillation loss")
    p.add_argument("--init", help="start from this checkpoint instead (e.g. --kl after a plain run, as the paper does)")
    p.add_argument("--no-ridge", action="store_true", help="random start, no ridge skip")
    p.add_argument("--time-masks", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="", help="suffix for the checkpoint name, e.g. _kl")
    a = p.parse_args()
    if a.init and len(a.layer) > 1:
        p.error("--init is one layer's checkpoint; give one --layer")
    model = SpeechLLM(a.llm, checkpointing=device() == "cuda")
    tr, dv = Features(a.train), Features(a.dev)
    for layer in a.layer:
        ridge = torch.load(Path(a.out) / f"ridge_L{layer}.pt", weights_only=True)
        if ridge["llm"] != a.llm:
            raise SystemExit(f"ridge_L{layer}.pt was fitted for {ridge['llm']}, not {a.llm}")
        train(tr, dv, model, ridge, layer, a.out, a.steps, a.batch_size, a.lr, a.kl, not a.no_ridge,
              a.time_masks, seed=a.seed, name=f"L{layer}{a.tag}", init=a.init)
