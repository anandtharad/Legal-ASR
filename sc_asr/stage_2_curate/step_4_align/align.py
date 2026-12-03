"""
Joins each span's model texts with its stretch of the court transcript (found by anchor.py), written to
<root>/aligned/<id>.jsonl. Words at the window's edges that no model heard are trimmed (erode_edges).
Step 2.5 (curate.py) builds the training text from these rows.
Run: python -m sc_asr.stage_2_curate.step_4_align.align ~/sc_asr_data
"""

import json
from pathlib import Path

from ... import textnorm
from ..step_2_audio.segment import Span
from ..step_3_transcribe.transcribe import PIPELINE_MODELS, load_hypotheses
from ..step_5_targets.repair import skeleton
from . import anchor

PIVOT = "whisper"        # the model whose text is matched against the transcript
MIN_COVERAGE = 0.35      # if fewer of its words are found, the transcript is not of this audio
MAX_ERODE = 0.40         # never trim more than this share of a window: beyond it the window is wrong, not its edges


def erode_edges(window, texts):
    """Drop words at either end of a window that no model wrote, exactly or as a sound-alike: clerk time
    marks, page references and citation numbers the transcript prints but nobody said. Stops at the first
    word any model has. Needs at least 2 model texts."""
    words = window.split()
    live = [t for t in texts if (t or "").strip()]
    if not words or len(live) < 2:
        return window
    heard = set()
    for t in live:
        for w in textnorm.loose(t).split() + textnorm.scoring(t).split():
            heard.update((w, "~" + skeleton(w)))
    any_number = any(w.isdigit() for w in heard)

    def was_heard(word):
        if word in heard or (skeleton(word) and "~" + skeleton(word) in heard):
            return True
        forms = textnorm.scoring(word).split()  # "twenty" -> "20": a spelled number counts if a model wrote a number
        return not forms or (word != forms[0] and forms[0].isdigit() and any_number)

    front, back = 0, len(words)
    while front < back and not was_heard(words[front]):
        front += 1
    while back > front and not was_heard(words[back - 1]):
        back -= 1
    if back - front < (1 - MAX_ERODE) * len(words):
        return window
    return " ".join(words[front:back])


def align_hearing(root, hearing_id):
    """Returns (rows, message); rows is None if the hearing cannot be aligned."""
    root = Path(root)
    spans = [Span(**d) for d in json.loads((root / "spans" / f"{hearing_id}.json").read_text())]
    texts = {}                                           # model -> list of Hypothesis, one per span
    for m in PIPELINE_MODELS:
        if (root / "hypothesis" / f"{hearing_id}.{m}.jsonl").exists():
            texts[m] = load_hypotheses(root, hearing_id, m)
    if not texts:
        return None, "no model output"

    # Each span's transcript window; empty if there is no transcript or it does not match the audio.
    windows = [""] * len(spans)
    ref_path = root / "reference" / f"{hearing_id}.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))["text"] if ref_path.exists() else ""
    if not ref.strip():
        message = "no transcript: rows written without transcript text"
    else:
        pivot = PIVOT if PIVOT in texts else next(iter(texts))
        report = anchor.anchor_spans(texts[pivot], ref)
        if report.check():
            return None, "transcript alignment broken: " + "; ".join(report.check()[:3])
        if report.coverage < MIN_COVERAGE:
            message = (f"only {100 * report.coverage:.1f}% of {pivot}'s words are in the transcript: "
                       f"it does not match this audio, rows written without transcript text")
        else:
            windows = [erode_edges(a.ref_text, [hyps[i].text for hyps in texts.values()])
                       for i, a in enumerate(report.anchors)]
            message = report.summary()

    rows = [{"span_id": s.span_id, "hearing_id": hearing_id, "start_s": round(s.start_s, 3),
             "duration_s": round(s.duration_s, 3), "ref_text": windows[i],
             **{m: hyps[i].text for m, hyps in texts.items()}}
            for i, s in enumerate(spans)]
    return rows, message


def run(root, hearing_ids=None):
    """Align every hearing that has spans. Returns the number of hearings that failed."""
    root = Path(root)
    out_dir = root / "aligned"
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (root / "spans").glob("*.json"))
    if hearing_ids:
        ids = [h for h in ids if h in hearing_ids]

    failed = 0
    for hid in ids:
        rows, message = align_hearing(root, hid)
        if rows is None:
            failed += 1
            print(f"  [FAIL] {hid}: {message}")
            continue
        (out_dir / f"{hid}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"  [ ok] {hid}: {message}", flush=True)
    print(f"\n  {len(ids) - failed} aligned, {failed} failed")
    return failed


if __name__ == "__main__":
    import argparse
    import sys
    parser = argparse.ArgumentParser(
        description="Join each span's model texts (<root>/hypothesis) with its part of the court "
                    "transcript (<root>/reference). Writes <root>/aligned/<id>.jsonl.")
    parser.add_argument("root", help="data folder")
    parser.add_argument("--hearings", nargs="*", help="only these hearing ids (default: all)")
    args = parser.parse_args()
    sys.exit(1 if run(args.root, args.hearings) else 0)
