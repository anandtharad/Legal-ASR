"""
Lists the word pairs the target rules could not decide (BODHAN's word vs the transcript's, both sounding alike
and both plausible), most frequent first, with an example. Nothing is changed: if you agree with a pair, add it
to verdicts.json by hand and re-run curate.py. Optional; the dataset was built with the verdicts already there.
Run: python -m sc_asr.stage_2_curate.step_5_targets.review_words ~/sc_asr_data
"""

import json
from pathlib import Path

from .curate import evidence, target_for


def undecided_pairs(root):
    """(BODHAN word, transcript word) -> list of example sentences (BODHAN's text of the span)."""
    vocab, names, verdicts, lexicon = evidence(root)
    pairs = {}
    for p in sorted((Path(root) / "aligned").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            undecided = []
            target_for(row, vocab, names, verdicts, lexicon, undecided)
            for d in undecided:
                pairs.setdefault((d["spine"], d["transcript"]), []).append(row.get("bodhan", ""))
    return pairs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Print the word pairs the target rules could not decide, for manual review.")
    parser.add_argument("root", help="data folder (needs <root>/aligned and <root>/reference)")
    parser.add_argument("--top", type=int, default=30, help="how many pairs to show (default: 30)")
    args = parser.parse_args()

    pairs = sorted(undecided_pairs(args.root).items(), key=lambda kv: -len(kv[1]))
    print(f"{len(pairs)} undecided pairs; BODHAN's word was kept for all of them.\n")
    for (spine, transcript), examples in pairs[:args.top]:
        print(f"{len(examples):5}x  BODHAN {spine!r:22} transcript {transcript!r}")
        print(f"        e.g. {examples[0][:100]!r}")
    print('\nTo decide a pair, add to "verdicts" in verdicts.json, then re-run curate.py:')
    print('  {"spine": "...", "transcript": "...", "verdict": "transcript", "note": "why"}')
    print('  verdict: "transcript" (use the transcript\'s word) or "spine" (keep BODHAN\'s)')
