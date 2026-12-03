"""
Transcribes every speech span with ASR models (models.py), written to <root>/hypothesis/<id>.<model>.jsonl.
Step 2.4 aligns these with the transcript; BODHAN's text becomes the base of each training target (step 2.5).
Run: HF_TOKEN=... python -m sc_asr.stage_2_curate.step_3_transcribe.transcribe ~/sc_asr_data
"""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import soundfile as sf

from ..step_2_audio.segment import Span
from .models import MODELS

PIPELINE_MODELS = ("whisper", "hima", "bodhan")     # the models used to build the dataset
# Spans given to a model at a time (as in the runs that built the dataset).
BATCH = {"whisper": 16, "hima": 16, "bodhan": 12, "maya": 8, "granite": 4, "parakeet": 8, "gnani": 1}


@dataclass
class Hypothesis:
    span_id: str
    hearing_id: str
    start_s: float
    end_s: float
    duration_s: float
    model: str
    text: str
    score: float | None = None      # BODHAN's mean log-probability; None for the others


def transcribe_hearing(wav_path, spans, model, batch_size):
    """All spans of one hearing -> list of Hypothesis, in span order.
    Spans are sent shortest first, so each batch holds spans of similar length."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    clips = [audio[max(0, int(s.start_s * sr)):min(len(audio), int(s.end_s * sr))] for s in spans]
    order = sorted(range(len(spans)), key=lambda i: len(clips[i]))
    rows = [None] * len(spans)
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        for i, row in zip(batch, model.transcribe([clips[i] for i in batch])):
            rows[i] = row
    return [Hypothesis(s.span_id, s.hearing_id, s.start_s, s.end_s, round(s.duration_s, 3), model.name,
                       (r or {}).get("text", ""), (r or {}).get("score"))
            for s, r in zip(spans, rows)]


def load_hypotheses(root, hearing_id, model):
    """One model's hypotheses for one hearing, as written by run()."""
    path = Path(root) / "hypothesis" / f"{hearing_id}.{model}.jsonl"
    return [Hypothesis(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(root, models=PIPELINE_MODELS, hearing_ids=None, device="cuda"):
    """Transcribe every hearing in <root>/spans with each model, one model at a time. Finished files are skipped."""
    root = Path(root)
    out_dir = root / "hypothesis"
    out_dir.mkdir(parents=True, exist_ok=True)
    span_files = sorted((root / "spans").glob("*.json"))
    if hearing_ids:
        span_files = [p for p in span_files if p.stem in hearing_ids]

    for name in models:
        todo = [p for p in span_files if not (out_dir / f"{p.stem}.{name}.jsonl").exists()]
        print(f"== {name}: {len(span_files) - len(todo)} done, {len(todo)} to do", flush=True)
        if not todo:
            continue
        model = MODELS[name](device)
        for span_file in todo:
            spans = [Span(**d) for d in json.loads(span_file.read_text())]
            t0 = time.time()
            hyps = transcribe_hearing(root / "audio_16k" / f"{span_file.stem}.wav", spans, model, BATCH[name])
            out = out_dir / f"{span_file.stem}.{name}.jsonl"
            tmp = out.with_name(out.name + ".tmp")          # write then rename: no half-written files
            tmp.write_text("".join(json.dumps(asdict(h), ensure_ascii=False) + "\n" for h in hyps), encoding="utf-8")
            tmp.rename(out)
            speed = sum(s.duration_s for s in spans) / max(1e-6, time.time() - t0)
            print(f"   [ ok] {span_file.stem:26} {len(hyps):5} spans  {speed:5.1f}x realtime  "
                  f"{sum(1 for h in hyps if not h.text)} empty", flush=True)
        del model
        try:
            import torch
            torch.cuda.empty_cache()                        # free the GPU for the next model
        except Exception:
            pass


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Transcribe the speech spans in <root>/spans with ASR models. Writes "
                    "<root>/hypothesis/<id>.<model>.jsonl; finished files are skipped. "
                    "BODHAN is a gated model: set HF_TOKEN.")
    parser.add_argument("root", help="data folder holding <root>/spans and <root>/audio_16k")
    parser.add_argument("--models", nargs="+", default=list(PIPELINE_MODELS), choices=list(MODELS),
                        help="models to run (default: whisper hima bodhan)")
    parser.add_argument("--hearings", nargs="*", help="only these hearing ids (default: all)")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:1 or cpu (default: cuda)")
    args = parser.parse_args()
    run(args.root, args.models, args.hearings, args.device)
