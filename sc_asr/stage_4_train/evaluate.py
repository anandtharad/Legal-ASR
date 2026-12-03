"""
Scores one model: WER on the test manifest (all spans, and the clean NED < 0.02 spans) and on 1000 LibriSpeech
test-clean utterances (how much general English it kept). run.sh calls it for the base, best and averaged models.
Run: python -m sc_asr.stage_4_train.evaluate ~/sc_asr_data runs/adapter/.../model.nemo --out eval.json --predictions preds/
"""

import json
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf

from .. import textnorm

LIBRISPEECH_URL = "https://openslr.trmal.net/resources/12/test-clean.tar.gz"


def wer(pairs):
    """Word error rate over (reference, hypothesis) pairs, both normalised with textnorm.scoring."""
    errors = words = 0
    for ref, hyp in pairs:
        r, h = textnorm.scoring(ref).split(), textnorm.scoring(hyp).split()
        errors += textnorm.edit_distance(r, h)
        words += len(r)
    return round(errors / max(1, words), 5)


def transcribe(model, rows, batch_size=16):
    """(reference, hypothesis) for every manifest row, in order."""
    hyps = model.transcribe([r["audio_filepath"] for r in rows], batch_size=batch_size)
    if isinstance(hyps, tuple):
        hyps = hyps[0]
    return [(r["text"], getattr(h, "text", h) or "") for r, h in zip(rows, hyps)]


def librispeech_rows(work_dir, n=1000):
    """LibriSpeech test-clean (downloaded once): n utterances, sorted by length, every k-th one,
    so every evaluation uses the same subset."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tgz = work_dir / "test-clean.tar.gz"
    if not tgz.is_file():
        urllib.request.urlretrieve(LIBRISPEECH_URL, tgz)
    root = work_dir / "LibriSpeech" / "test-clean"
    if not root.is_dir():
        with tarfile.open(tgz) as tf:
            tf.extractall(work_dir, filter="data")
    rows = []
    for trans in sorted(root.rglob("*.trans.txt")):            # one "<utterance id> <TEXT>" per line
        for line in trans.read_text(encoding="utf-8").splitlines():
            uid, _, text = line.partition(" ")
            flac = trans.parent / f"{uid}.flac"
            if line.strip() and flac.is_file():
                info = sf.info(str(flac))
                rows.append({"audio_filepath": str(flac), "text": text.strip().lower(),
                             "duration": round(info.frames / float(info.samplerate), 3)})
    rows.sort(key=lambda r: r["duration"])
    if n and len(rows) > n:
        rows = rows[::max(1, len(rows) // n)][:n]
    return rows


def write_predictions(path, rows, pairs, id_of):
    """One line per utterance: its id, reference and the model's output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": id_of(r), "ref": ref, "hyp": hyp, **({"clean": r["clean"]} if "clean" in r else {})},
                                       ensure_ascii=False) + "\n" for r, (ref, hyp) in zip(rows, pairs)), encoding="utf-8")


def evaluate(model, root, librispeech=1000, predictions=None):
    """{"test_wer", "test_clean_wer", "librispeech_wer"} for one model. With `predictions` (a folder), also writes
    test.jsonl and librispeech.jsonl there: every utterance's reference and output."""
    root = Path(root)
    rows = [json.loads(x) for x in open(root / "manifests" / "test_manifest.jsonl", encoding="utf-8") if x.strip()]
    pairs = transcribe(model, rows)
    result = {"test_wer": wer(pairs),
              "test_clean_wer": wer([p for p, r in zip(pairs, rows) if r.get("clean", 1)])}
    if predictions:
        write_predictions(Path(predictions) / "test.jsonl", rows, pairs, lambda r: r["span_id"])
    if librispeech:
        ls_rows = librispeech_rows(root / "librispeech", librispeech)
        ls_pairs = transcribe(model, ls_rows)
        result["librispeech_wer"] = wer(ls_pairs)
        if predictions:
            write_predictions(Path(predictions) / "librispeech.jsonl", ls_rows, ls_pairs,
                              lambda r: Path(r["audio_filepath"]).stem)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Score a NeMo model on <root>/manifests/test_manifest.jsonl and on LibriSpeech test-clean. "
                    "MODEL is a .nemo file or a pretrained name (e.g. nvidia/stt_en_conformer_ctc_large).")
    parser.add_argument("root", help="data folder holding manifests/test_manifest.jsonl")
    parser.add_argument("model", help=".nemo file or pretrained model name")
    parser.add_argument("--librispeech", type=int, default=1000,
                        help="LibriSpeech utterances to score, 0 to skip (default: 1000)")
    parser.add_argument("--out", default=None, help="also write the result to this JSON file")
    parser.add_argument("--predictions", default=None,
                        help="also write every utterance's output to this folder (test.jsonl, librispeech.jsonl)")
    args = parser.parse_args()

    import nemo.collections.asr as nemo_asr
    load = nemo_asr.models.ASRModel.restore_from if args.model.endswith(".nemo") \
        else nemo_asr.models.ASRModel.from_pretrained
    import torch
    model = load(args.model).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    result = {"model": args.model, **evaluate(model, args.root, args.librispeech, args.predictions)}
    print(json.dumps(result, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))
