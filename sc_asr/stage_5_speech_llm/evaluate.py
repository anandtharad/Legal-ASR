"""
Transcribes stored clips with trained bridges (or ridge maps alone) and scores them with the same WER as stage 4.
Writes <out>/<set>/<checkpoint name>.jsonl, one line per clip, which compare_layers.py reads.
Run: python -m sc_asr.stage_5_speech_llm.evaluate ~/sc_asr_data/features/test runs/speech_llm/L*.pt --out runs/speech_llm/predictions
"""

import json
import time
from pathlib import Path

import torch

from ..stage_4_train.evaluate import wer, write_predictions
from . import bridge as B
from .features import Features
from .speech_llm import LLM, SpeechLLM, device


def load_any(path):
    """(module, layer, llm name) from a bridge checkpoint or a ridge_L<layer>.pt"""
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if "W" in raw:
        return B.RidgeOnly(raw, raw["frames_per_token"]), raw["layer"], raw["llm"]
    net, cfg = B.load(path)
    return net, cfg["patch_layer"], cfg.get("llm", LLM)


@torch.no_grad()
def transcribe(feats, net, layer, llm, batch=16):
    """[(reference, hypothesis)] in the features' order."""
    net.to(device()).eval()
    order = sorted(range(len(feats)), key=lambda i: feats.rows[i]["frames"])
    hyps = [None] * len(feats)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        x, n, _ = feats.batch(idx)
        v, k = net(x.to(device()), n.to(device()))
        limit = 12 + int(n.max()) * 8 // 50               # 8 tokens a second: stops a repetition loop
        for i, h in zip(idx, llm.transcribe(v, k, layer, limit)):
            hyps[i] = h
    return [(r["text"], h) for r, h in zip(feats.rows, hyps)]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="WER of speech-LLM checkpoints on stored clips.")
    p.add_argument("features", help="features folder (its name is the set's name)")
    p.add_argument("checkpoints", nargs="+", help="L*.pt, ridge_L*.pt or L3Voice's l3voice_4b_pt.pt")
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    feats, llm = Features(a.features), None
    for ckpt in a.checkpoints:
        net, layer, name = load_any(ckpt)
        if llm is None or llm.name != name:
            llm = SpeechLLM(name)
        t0 = time.time()
        got = transcribe(feats, net, layer, llm, a.batch_size)
        write_predictions(Path(a.out) / Path(a.features).name / f"{Path(ckpt).stem}.jsonl", feats.rows, got,
                          lambda r: r.get("span_id") or Path(r["audio_filepath"]).stem)
        clean = [g for g, r in zip(got, feats.rows) if r.get("clean", 1)]
        print(json.dumps({"checkpoint": Path(ckpt).stem, "layer": layer, "wer": wer(got), "clean_wer": wer(clean),
                          "clips": len(got), "seconds": round(time.time() - t0)}), flush=True)
