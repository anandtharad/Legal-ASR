"""
One table for a layer sweep: WER of each checkpoint, split into substitutions, deletions and insertions, and the
difference from a baseline checkpoint with a 95% interval (paired bootstrap over clips).
Run: python -m sc_asr.stage_5_speech_llm.compare_layers runs/speech_llm/predictions/test --baseline L0
"""

import json
from pathlib import Path

import numpy as np

from .. import textnorm


def edits(ref, hyp):
    """(substitutions, deletions, insertions) of one cheapest alignment of two word lists."""
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]            # (cost, sub, del, ins)
    for i, r in enumerate(ref, 1):
        cur = [(i, 0, i, 0)]
        for j, h in enumerate(hyp, 1):
            c, s, d, n = prev[j - 1]
            options = [(c + (r != h), s + (r != h), d, n)]
            c, s, d, n = prev[j]
            options.append((c + 1, s, d + 1, n))
            c, s, d, n = cur[j - 1]
            options.append((c + 1, s, d, n + 1))
            cur.append(min(options, key=lambda o: o[0]))
        prev = cur
    return prev[-1][1:]


def load(path):
    """{clip id: (sub, del, ins, reference words, clean)}"""
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        ref, hyp = (textnorm.scoring(r[k]).split() for k in ("ref", "hyp"))
        out[r["id"]] = (*edits(ref, hyp), len(ref), r.get("clean", 1))
    return out


def interval(a, b, n=2000, seed=0):
    """95% interval of WER(a) - WER(b), resampling clips."""
    pick = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    words = a[pick, 3].sum(1)
    return np.percentile((a[pick, :3].sum((1, 2)) - b[pick, :3].sum((1, 2))) / words, [2.5, 97.5])


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="WER table of a layer sweep.")
    p.add_argument("folder", help="predictions of one set, one .jsonl per checkpoint")
    p.add_argument("--baseline", default="L0")
    a = p.parse_args()
    runs = {f.stem: load(f) for f in sorted(Path(a.folder).glob("*.jsonl"))}
    if a.baseline not in runs:
        raise SystemExit(f"no {a.baseline}.jsonl in {a.folder}; there are: {', '.join(runs)}")
    ids = list(runs[a.baseline])
    for name, r in runs.items():
        if r.keys() != runs[a.baseline].keys():
            raise SystemExit(f"{name} was scored on different clips than {a.baseline}")
    table = {name: np.array([r[i] for i in ids], dtype=float) for name, r in runs.items()}
    base = table[a.baseline]
    print(f"{'checkpoint':16} {'WER':>7} {'clean':>7} {'sub':>7} {'del':>7} {'ins':>7}   difference from {a.baseline} [95%]")
    for name, t in sorted(table.items(), key=lambda kv: kv[1][:, :3].sum() / kv[1][:, 3].sum()):
        words, clean = t[:, 3].sum(), t[t[:, 4] > 0]
        s, d, i = t[:, :3].sum(0) / words
        lo, hi = interval(t, base)
        print(f"{name:16} {s + d + i:7.4f} {clean[:, :3].sum() / max(1, clean[:, 3].sum()):7.4f} {s:7.4f} {d:7.4f} "
              f"{i:7.4f}   " + ("" if name == a.baseline else f"{s + d + i - base[:, :3].sum() / words:+.4f} [{lo:+.4f}, {hi:+.4f}]"))
