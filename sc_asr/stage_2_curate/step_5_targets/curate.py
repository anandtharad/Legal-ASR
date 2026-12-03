"""
Builds each span's training text (the target): BODHAN's words corrected toward the court transcript by the
rules in arbitrate.py, then courtroom terms repaired and split contractions rejoined (repair.py), written to
<root>/targets/<id>.jsonl. Stage 3 filters these and turns them into manifests.
Run: python -m sc_asr.stage_2_curate.step_5_targets.curate ~/sc_asr_data
"""

import json
from pathlib import Path

from . import arbitrate, repair

VERDICTS = Path(__file__).resolve().parent / "verdicts.json"   # reviewed decisions for recurring word pairs


def evidence(root):
    """What the rules consult, built once from all transcripts: word counts, speaker names, reviewed verdicts,
    courtroom phrases."""
    texts = [json.loads(p.read_text(encoding="utf-8")).get("raw_text", "")
             for p in sorted((Path(root) / "reference").glob("*.json"))]
    return (arbitrate.corpus_vocab(texts), repair.proper_names(texts), arbitrate.load_verdicts(VERDICTS),
            repair.build_lexicon(texts))


def target_for(row, vocab, names, verdicts, lexicon, undecided=None):
    """One aligned row -> its target text (or None if it has no BODHAN text or no transcript window)."""
    spine, window = (row.get("bodhan") or "").strip(), (row.get("ref_text") or "").strip()
    if not spine or not window:
        return None
    witnesses = {m: row[m] for m in ("whisper", "hima") if (row.get(m) or "").strip()}
    text, _ = arbitrate.build_target(spine, window, vocab, undecided, witnesses=witnesses,
                                     names=names, verdicts=verdicts)
    text, _ = repair.repair_text(text, window, lexicon, peers=list(witnesses.values()), vocab=vocab)
    return repair.join_contractions(text)


def run(root, hearing_ids=None):
    """Build targets for every hearing in <root>/aligned."""
    root = Path(root)
    out_dir = root / "targets"
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab, names, verdicts, lexicon = evidence(root)
    print(f"  evidence: {len(vocab)} words and word pairs, {len(names)} names, {len(verdicts)} verdicts, "
          f"{len(lexicon)} courtroom phrases")

    paths = sorted((root / "aligned").glob("*.jsonl"))
    if hearing_ids:
        paths = [p for p in paths if p.stem in hearing_ids]
    for p in paths:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        targets = []
        for r in rows:
            text = target_for(r, vocab, names, verdicts, lexicon)
            if text is not None:
                targets.append({"span_id": r["span_id"], "hearing_id": r["hearing_id"],
                                "start_s": r["start_s"], "duration_s": r["duration_s"],
                                "target": text, "reference": r["ref_text"].strip()})
        (out_dir / p.name).write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in targets),
                                      encoding="utf-8")
        print(f"  [ ok] {p.stem:26} {len(targets):5} targets of {len(rows)} spans", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Build the training text for every aligned span (<root>/aligned) and write "
                    "<root>/targets/<id>.jsonl.")
    parser.add_argument("root", help="data folder")
    parser.add_argument("--hearings", nargs="*", help="only these hearing ids (default: all)")
    args = parser.parse_args()
    run(args.root, args.hearings)
