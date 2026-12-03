"""
One table per training run in results/: each checkpoint's test WER (all spans, clean spans) and LibriSpeech
retention (its LibriSpeech WER divided by the base model's, on the same 1000 test-clean utterances; per-utterance
outputs in <run>/librispeech/). WERs are re-computed from the saved predictions;
with --targets the references come from a targets file instead (e.g. after the targets were repaired).
Each run keeps its per-span test outputs in predictions/: base.jsonl, and a folder per fine-tuned model with one
file per checkpoint (epoch_01.jsonl ..., best.jsonl, averaged_best3.jsonl).
Run: python -m sc_asr.stage_4_train.compare_runs [--targets data/org/all.jsonl]
"""

import json
from pathlib import Path

from .. import textnorm
from ..stage_3_process import filters
from ..stage_3_process.create_and_filter_manifest import CLEAN_MAX

RESULTS = Path(__file__).resolve().parents[2] / "results"


def wer(pairs):
    """Word error rate over (reference, hypothesis) pairs, both normalised with textnorm.scoring."""
    errors = words = 0
    for ref, hyp in pairs:
        r, h = textnorm.scoring(ref).split(), textnorm.scoring(hyp).split()
        errors += textnorm.edit_distance(r, h)
        words += len(r)
    return errors / max(1, words)


def label(name, lora_impl):
    """'lora/avg-top3' -> 'adapter, averaged': the saved runs call both the NeMo adapter and PEFT LoRA 'lora'."""
    leg, tag = name.split("/")
    method = {"base": "base", "full": "full fine-tune"}.get(leg) or ("adapter" if lora_impl == "nemo" else "peft-lora")
    if tag == "base":
        return method
    return f"{method}, " + {"saved-best": "best", "avg-top3": "averaged (best 3)"}.get(tag, tag.replace("epoch", "epoch "))


def load_targets(path):
    """span_id -> (target, clean) from a targets file with span_id, target and reference."""
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            ned = filters.ned(r["reference"], r["target"])
            out[r["span_id"]] = (r["target"], ned is not None and ned < CLEAN_MAX)
    return out


def file_order(f):
    """base.jsonl first, then each model folder: epoch_01 ... epoch_NN, best, averaged_best3."""
    if f.stem == "base":
        return (0, "", 0)
    rank = {"best": 1000, "averaged_best3": 1001}
    return (1, f.parent.name, rank.get(f.stem) or int(f.stem.split("_")[-1]))


def scores(run, targets=None):
    """{checkpoint: (test WER, test clean WER, LibriSpeech retention or None, readable label)} for one run."""
    files = sorted(run.glob("predictions/**/*.jsonl"), key=file_order)
    if not files:
        return None
    results = json.loads(next(run.rglob("results.json")).read_text())
    impl = (results.get("lora") or {}).get("impl")
    # LibriSpeech: per-utterance outputs in librispeech/ (base, best, averaged); per-epoch totals in results.json
    recorded = {(r["leg"], r["tag"]): r["wer_scoring"] for r in results.get("ls_evals", [])}
    retention = {k: v / recorded[("base", "base")] for k, v in recorded.items()}
    folder = {"adapter": "lora", "peft_lora": "lora", "full_finetune": "full"}
    measured = {}
    for f in run.glob("librispeech/**/*.jsonl"):
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        key = ("base", "base") if f.stem == "base" else \
            (folder[f.parent.name], {"best": "saved-best", "averaged_best3": "avg-top3"}[f.stem])
        measured[key] = sum(r["errors"] for r in rows) / sum(r["ref_words"] for r in rows)
    retention.update({k: v / measured[("base", "base")] for k, v in measured.items()})   # each ratio like for like

    every, clean = {}, {}
    for line in (line for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()):
        r = json.loads(line)
        ref, is_clean = r["ref"], r.get("clean_band", 1)
        if targets is not None:
            ref, is_clean = targets[r["id"]]
        name = f"{r['leg']}/{r['tag']}"
        every.setdefault(name, []).append((ref, r["hyp"]))
        if is_clean:
            clean.setdefault(name, []).append((ref, r["hyp"]))

    out = {}
    for name in every:
        out[name] = (wer(every[name]), wer(clean[name]), retention.get(tuple(name.split("/"))),
                     label(name, impl))
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Re-score every training run in results/ from its saved "
                                                 "predictions: test WER (all, clean) and LibriSpeech retention.")
    parser.add_argument("--targets", help="score against this targets file (span_id, target, reference), "
                                          "e.g. the dataset's data/org/all.jsonl, instead of the saved references")
    args = parser.parse_args()
    targets = load_targets(args.targets) if args.targets else None
    for run in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        table = scores(run, targets)
        if table is None:
            continue
        print(f"\n{run.name}")
        print(f"  {'checkpoint':34} {'test all':>9} {'test clean':>11} {'LibriSpeech':>12}")
        for all_wer, clean_wer, kept, name in table.values():
            print(f"  {name:34} {all_wer:9.5f} {clean_wer:11.5f} "
                  f"{f'{kept:.2f}x' if kept else '-':>12}")
