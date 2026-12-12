"""
End-to-end dry run of stages 2.1, 2.4, 2.5 and 3 on a synthetic hearing: no GPU, no downloads,
no court data. Builds a small fake data root (transcript, speech spans, three models' hypotheses,
a tone mp3), then calls the real pipeline code on it and prints what each step produced.

What it does NOT cover: segment.py (needs silero-vad), transcribe.py (needs the GPU models) and
stage 4 (needs NeMo). Those are stubbed with generated data of the same schema.

Run: python tools/dry_run.py [--root DIR] [--keep] [--text-from TRANSCRIPT.pdf]
"""

import argparse
import json
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sc_asr import textnorm                                                    # noqa: E402
from sc_asr.stage_2_curate.step_2_audio.segment import Span                    # noqa: E402
from sc_asr.stage_2_curate.step_3_transcribe.transcribe import Hypothesis      # noqa: E402

# One hearing per split, so the split-by-case-group check in stage 3 is exercised:
# 161132009 is test and 129962005 is dev in sc_asr/stage_3_process/splits.json; anything else is train.
HEARINGS = {"161132009_2023-12-12": "test", "129962005_2024-02-27": "dev", "279352017_2024-01-11": "train"}

# Court-style text in the register the real transcripts use: forms of address, citations, Latin terms.
SOURCE_TEXT = """
CHIEF JUSTICE: Mr. Attorney General, we have your written submissions. Please proceed.
MR. ATTORNEY GENERAL: My Lords, the question referred to this Bench is whether the State has
legislative competence over industrial alcohol under Entry 33 of List III. Your Lordships will
recall that Synthetics and Chemicals was decided by a seven-judge Bench in 1990.
JUSTICE B: Which volume are you reading from?
MR. ATTORNEY GENERAL: Volume 1(a), page 29, My Lord. The citation is 2001 Volume 5 SCC 519.
I am deeply obliged. The impugned notification was issued under Section 2 of the IDR Act read
with Section 18, and the High Court held that the field was unoccupied.
MR. SIBAL: Your Lordships, with respect, that submission cannot be accepted. The ratio in
Synthetics too is erroneous on both counts, and the reference order dated 08-12-2010 doubts its
correctness after meticulously examining the judgment.
CHIEF JUSTICE: Mr. Sibal, is this a matter pertaining to potable alcohol or to rectified spirit?
MR. SIBAL: Rectified spirit, My Lord, which is also called ethyl alcohol. Per incuriam, the
earlier Bench did not consider Entry 8 of List II at all.
JUSTICE B: We will hear the Solicitor General after lunch. List it on Monday.
MR. SOLICITOR GENERAL: As Your Lordships please. I have no objection. May I mention one thing,
My Lord, the Registrar Judicial has not yet circulated the paper book to all the parties.
CHIEF JUSTICE: Let the Registry do the needful by five p.m. tomorrow. Order accordingly.
"""


def fake_pdf(root, hearing_id, text):
    """transcript.pdf_to_text() reuses <id>.txt next to the PDF, so a stub PDF plus the text is enough
    to drive the real parser without poppler or a real court PDF."""
    d = root / "transcripts"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{hearing_id}.pdf").write_bytes(b"")                      # only its name is used
    # Mimic pdftotext -layout output: a page number, a footer and numbered lines.
    lines = ["1", "                    SUPREME COURT OF INDIA", ""]
    for i, line in enumerate((t.strip() for t in text.strip().splitlines() if t.strip()), 1):
        lines.append(f"{i:>3}    {line}")
    lines += ["", "Transcribed by TERES", "2"]
    (d / f"{hearing_id}.txt").write_text("\n".join(lines), encoding="utf-8")


def corrupt(words, rng, rate):
    """An ASR model's view of a stretch of transcript: drop a few words, mangle a few, add a filler.
    Roughly what Whisper/BODHAN/Hima disagree about, so the NED filter has something to judge."""
    out = []
    for w in words:
        r = rng.random()
        if r < rate * 0.35:
            continue                                                  # deletion
        if r < rate * 0.7 and len(w) > 4:
            out.append(w[:-2] + w[-1] if rng.random() < 0.5 else w[:-1])   # near-miss
            continue
        if r < rate * 0.8:
            out.append("uh")
        out.append(w)
    return out


def fake_spans_and_hypotheses(root, hearing_id, reference, rng, n_spans=40):
    """Cut the reference text into consecutive stretches and give each one a span and three model texts.
    Mirrors what segment.py + transcribe.py write, so step 2.4 runs on the real schema."""
    words = [w for w in textnorm.loose(reference).split() if not any(c.isdigit() for c in w)]
    per = max(6, len(words) // n_spans)
    spans, hyps = [], {m: [] for m in ("whisper", "hima", "bodhan")}
    t = 1.0
    for i in range(0, len(words) - per, per):
        chunk = words[i:i + per]
        dur = round(len(chunk) / 2.6, 3)                              # ~2.6 words a second
        span = Span(span_id=f"{hearing_id}_{i // per:06d}", hearing_id=hearing_id,
                    start_s=round(t, 3), end_s=round(t + dur, 3))
        spans.append(span)
        t += dur + 0.4
        for model, rate in (("whisper", 0.10), ("hima", 0.16), ("bodhan", 0.08)):
            text = " ".join(corrupt(chunk, rng, rate))
            hyps[model].append(Hypothesis(span.span_id, hearing_id, span.start_s, span.end_s,
                                          round(span.duration_s, 3), model, text,
                                          round(-0.2 - rng.random() / 5, 4) if model == "bodhan" else None))
    (root / "spans").mkdir(parents=True, exist_ok=True)
    (root / "spans" / f"{hearing_id}.json").write_text(json.dumps([asdict(s) for s in spans], indent=1))
    (root / "hypothesis").mkdir(parents=True, exist_ok=True)
    for model, rows in hyps.items():
        (root / "hypothesis" / f"{hearing_id}.{model}.jsonl").write_text(
            "".join(json.dumps(asdict(h), ensure_ascii=False) + "\n" for h in rows), encoding="utf-8")
    return spans[-1].end_s if spans else 1.0


def fake_mp3(root, hearing_id, seconds):
    """A tone of the right length, so stage 3's ffmpeg clip cutting does real work."""
    d = root / "audio_raw"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{hearing_id}.mp3"
    if out.exists():
        return
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", f"sine=frequency=220:duration={seconds + 5:.0f}", "-ar", "16000", "-ac", "1",
                    str(out)], check=True)


def step(n, title):
    print(f"\n=== {n}  {title}\n" + "-" * 78)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="where to build the fake data root (default: a temp dir)")
    ap.add_argument("--keep", action="store_true", help="keep the data root instead of deleting it")
    ap.add_argument("--text-from", metavar="PDF",
                    help="use a real transcript PDF's text instead of the built-in sample")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    root = Path(args.root) if args.root else Path(tempfile.mkdtemp(prefix="sc_asr_dry_"))
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    print(f"data root: {root}")

    source = SOURCE_TEXT
    if args.text_from:
        from sc_asr.stage_2_curate.step_1_transcripts import transcript as tr
        source = tr.pdf_to_text(args.text_from)

    step("0/5", "build the fake hearing (stands in for stage 1, 2.2 segment and 2.3 transcribe)")
    for hearing_id in HEARINGS:
        fake_pdf(root, hearing_id, source)
    print(f"  wrote {len(HEARINGS)} transcripts to {root / 'transcripts'}")

    step("1/5", "step 2.1 transcript.py: PDF text -> reference JSON   [REAL CODE]")
    from sc_asr.stage_2_curate.step_1_transcripts import transcript
    if transcript.run(root):
        sys.exit("transcript parsing failed")

    step("2/5", "stand in for 2.2/2.3: spans + three models' hypotheses")
    for hearing_id in HEARINGS:
        ref = json.loads((root / "reference" / f"{hearing_id}.json").read_text())["text"]
        end = fake_spans_and_hypotheses(root, hearing_id, ref, rng)
        fake_mp3(root, hearing_id, end)
        n = len(json.loads((root / "spans" / f"{hearing_id}.json").read_text()))
        print(f"  {hearing_id:24} {n:4} spans, 3 hypothesis files, {end:.0f}s of audio")

    step("3/5", "step 2.4 align.py + anchor.py: place every span in the transcript   [REAL CODE]")
    from sc_asr.stage_2_curate.step_4_align import align
    if align.run(root):
        sys.exit("alignment failed")

    step("4/5", "step 2.5 curate.py + arbitrate.py + repair.py: build the targets   [REAL CODE]")
    from sc_asr.stage_2_curate.step_5_targets import curate
    curate.run(root)
    sample = [json.loads(x) for x in
              (root / "targets" / f"{list(HEARINGS)[0]}.jsonl").read_text().splitlines() if x.strip()]
    from sc_asr.stage_3_process import filters
    print("\n  three targets against their transcript window:")
    for r in sample[:3]:
        print(f"    NED {filters.ned(r['reference'], r['target']):.3f}  target   {r['target'][:84]}")
        print(f"{'':20}reference {r['reference'][:84]}")

    step("5/5", "stage 3 create_and_filter_manifest.py: filter, split by case, cut clips   [REAL CODE]")
    from sc_asr.stage_3_process import create_and_filter_manifest as manifest
    if manifest.run(root, workers=4):
        sys.exit("some clips failed to cut")

    print("\n" + "=" * 78)
    print("Every pure-Python stage ran on the real code paths. Next, with real data and a GPU:")
    print("  stage 2.2 segment.py (silero-vad), 2.3 transcribe.py (Whisper/Hima/BODHAN), stage 4 (NeMo)")
    if not args.keep and not args.root:
        shutil.rmtree(root, ignore_errors=True)
    else:
        print(f"\ndata root kept at {root}")


if __name__ == "__main__":
    main()
