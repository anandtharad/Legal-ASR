"""
Early model comparison, run once to choose the models transcribe.py uses (Whisper, Hima, BODHAN): every candidate
transcribes a 20-minute window of 3 hearings and is scored against the court transcript and against each other.
Writes <out>/comparison.json (the scores) and <out>/hypotheses.jsonl (every model's text per span).
Run: HF_TOKEN=... python -m sc_asr.stage_2_curate.step_3_transcribe.compare_models ~/sc_asr_data ~/model_comparison hearings.csv
"""

import json
import shutil
from pathlib import Path

from ... import textnorm
from ...stage_1_fetch import catalog
from ..step_2_audio import prep, segment
from ..step_4_align import anchor
from . import transcribe
from .models import MODELS

# The model whose text places each span in the transcript. Its own words define the windows every
# model is scored against, which slightly favours it. align.py also uses whisper.
PIVOT = "whisper"
START_AT = 0.25          # each window starts a quarter of the way into the hearing


def pick_hearings(hearings, n):
    """n hearings from different cases, spread from short to long."""
    by_case = {}
    for h in sorted(hearings, key=lambda x: x.duration_min):
        by_case.setdefault(h.case_key, []).append(h)
    ordered = sorted((v[len(v) // 2] for v in by_case.values()), key=lambda x: x.duration_min)
    n = min(n, len(ordered))
    if n <= 1:
        return ordered[:1]
    return [ordered[round(i * (len(ordered) - 1) / (n - 1))] for i in range(n)]


def prepare(root, out, hearings, minutes, start_at=START_AT):
    """Cut a window of each hearing into <out>/audio_16k and copy its reference text."""
    (out / "reference").mkdir(parents=True, exist_ok=True)
    for h in hearings:
        start = int(h.duration_min * 60 * start_at)
        start = min(start, max(0, int(h.duration_min * 60) - int(minutes * 60)))   # stay inside the hearing
        prep.convert(root / "audio_raw" / f"{h.hearing_id}.mp3", out / "audio_16k" / f"{h.hearing_id}.wav",
                     max_seconds=minutes * 60, start_seconds=start)
        shutil.copy(root / "reference" / f"{h.hearing_id}.json", out / "reference")
        print(f"  {h.hearing_id}: {minutes} min from {start // 60}:{start % 60:02d}")


def wer(pairs):
    """Word error rate over (reference, hypothesis) pairs, using textnorm.loose."""
    edits = words = 0
    for ref, hyp in pairs:
        r, h = textnorm.loose(ref).split(), textnorm.loose(hyp).split()
        if r:
            edits += textnorm.edit_distance(r, h)
            words += len(r)
    return edits / max(1, words)


def score(out, ids, models, pivot):
    """WER of each model against each span's transcript window, and of each model against each other."""
    texts = {m: {} for m in models}           # model -> hearing -> list of span texts
    windows, span_ids = {}, {}                # hearing -> transcript windows / span ids
    for hid in ids:
        hyps = {m: transcribe.load_hypotheses(out, hid, m) for m in models}
        for m in models:
            texts[m][hid] = [h.text for h in hyps[m]]
        span_ids[hid] = [h.span_id for h in hyps[models[0]]]
        ref = json.loads((out / "reference" / f"{hid}.json").read_text())["text"]
        windows[hid] = [a.ref_text for a in anchor.anchor_spans(hyps[pivot], ref).anchors]

    def pairs(a, b):
        return [(x, y) for hid in ids for x, y in zip(a[hid], b[hid])]
    vs_transcript = {m: round(wer(pairs(windows, texts[m])), 3) for m in models}
    pairwise = {a: {b: round(wer(pairs(texts[a], texts[b])), 3) for b in models if b != a} for a in models}
    rows = [{"span_id": span_ids[hid][i], "ref_text": w, **{m: texts[m][hid][i] for m in models}}
            for hid in ids for i, w in enumerate(windows[hid])]
    return vs_transcript, pairwise, rows


def run(root, out, csv_path, n_hearings=3, minutes=20, start_at=START_AT, models=None,
        device="cuda", pivot=PIVOT):
    root, out = Path(root), Path(out)
    models = list(models or [m for m in MODELS if m != "gnani"])
    if pivot not in models:
        raise SystemExit(f"--pivot {pivot} must be one of the compared models {models}")
    hearings = pick_hearings(catalog.load(csv_path), n_hearings)
    ids = [h.hearing_id for h in hearings]

    prepare(root, out, hearings, minutes, start_at)
    segment.run(out, ids)
    transcribe.run(out, models, ids, device)
    vs_transcript, pairwise, rows = score(out, ids, models, pivot)

    print("\n  WER against the transcript (lower = closer to the court record):")
    for m, v in sorted(vs_transcript.items(), key=lambda kv: kv[1]):
        print(f"    {m:9} {v:.3f}")
    print("\n  Pairwise WER (row = reference):")
    print("    " + " " * 9 + "".join(f"{b[:8]:>9}" for b in models))
    for a in models:
        print(f"    {a:9}" + "".join(f"{'-':>9}" if a == b else f"{pairwise[a][b]:>9.3f}" for b in models))

    report = {"hearings": ids, "minutes_per_hearing": minutes, "models": models, "pivot": pivot,
              "wer_vs_transcript": vs_transcript, "pairwise_wer": pairwise}
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    (out / "hypotheses.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                          encoding="utf-8")
    print(f"\n  wrote {out / 'comparison.json'} and {out / 'hypotheses.jsonl'}")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Compare candidate ASR models on a window of a few hearings: WER against the "
                    "court transcript and between models. Needs stage 1 and step 2.1 done in <root>.")
    parser.add_argument("root", help="data folder with audio_raw/ and reference/")
    parser.add_argument("out", help="folder for the comparison (its own audio, spans, outputs)")
    parser.add_argument("csv", help="path to the assignment CSV")
    parser.add_argument("--hearings", type=int, default=3, help="how many hearings (default: 3)")
    parser.add_argument("--minutes", type=float, default=20, help="minutes per hearing (default: 20)")
    parser.add_argument("--models", nargs="+", choices=list(MODELS),
                        help="models to compare (default: all except gnani; add gnani with GNANI_API_KEY)")
    parser.add_argument("--pivot", default=PIVOT, choices=list(MODELS),
                        help="model whose text places spans in the transcript (default: whisper)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.root, args.out, args.csv, args.hearings, args.minutes, models=args.models,
        device=args.device, pivot=args.pivot)
