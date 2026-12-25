"""
Fits the closed-form linear map audio frames -> LLM hidden states before layer L, for several L in one pass
(no gradients). Each clip's frames are averaged into as many equal bins as its text has tokens. The penalty is
chosen per layer by cosine similarity on dev clips. Writes one ridge_L<layer>.pt per layer.
Run: python -m sc_asr.stage_5_speech_llm.fit_ridge ~/sc_asr_data/features/{train,dev} runs/speech_llm --layers 0 3 6
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .bridge import LAMBDAS, RidgeSums, pool
from .features import Features


def pairs(feats, llm, layers, n):
    """(pooled audio, {layer: text states}) for up to n clips, spread over the set."""
    step = max(1, len(feats) // n)
    for i in list(range(0, len(feats), step))[:n]:
        ys = llm.text_states(feats.rows[i]["text"], layers)
        yield pool(feats.frames(i), len(ys[layers[0]])), ys, feats.rows[i]["frames"]


def fit(train, dev, llm, layers, out, n_train=1000, n_dev=100):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sums, frames = RidgeSums(train.d, llm.d, layers), 0
    for x, ys, t in pairs(train, llm, layers, n_train):
        sums.add(x, ys)
        frames += t
    held = list(pairs(dev, llm, layers, n_dev))
    x = torch.cat([h[0] for h in held])
    y = {l: torch.cat([h[1][l] for h in held]) for l in layers}
    best = {}
    for lam in LAMBDAS:
        for l, r in sums.solve(lam).items():
            cos = F.cosine_similarity((x - r["x_mean"]) @ r["W"] + r["y_mean"], y[l]).mean().item()
            if l not in best or cos > best[l]["dev_cosine"]:
                best[l] = {**r, "lambda": lam, "dev_cosine": cos}
    for l, r in best.items():
        # The mean text vector alone already scores this; only the excess is something the audio predicted.
        r["mean_cosine"] = F.cosine_similarity(r["y_mean"][None], y[l]).mean().item()
        torch.save({**r, "layer": l, "llm": llm.name, "frames_per_token": frames / sums.n}, out / f"ridge_L{l}.pt")
        print(json.dumps({"layer": l, "lambda": r["lambda"], "dev_cosine": round(r["dev_cosine"], 4),
                          "mean_cosine": round(r["mean_cosine"], 4), "norm": round(r["norm"], 3)}), flush=True)


if __name__ == "__main__":
    import argparse
    from .speech_llm import LLM, SpeechLLM
    p = argparse.ArgumentParser(description="Closed-form audio -> hidden-state maps for several layers.")
    p.add_argument("train", help="features folder")
    p.add_argument("dev", help="features folder")
    p.add_argument("out")
    p.add_argument("--layers", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8])
    p.add_argument("--llm", default=LLM)
    p.add_argument("--clips", type=int, default=1000)
    a = p.parse_args()
    fit(Features(a.train), Features(a.dev), SpeechLLM(a.llm), a.layers, a.out, a.clips)
