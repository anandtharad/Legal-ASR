"""
Turns the training targets into training data: keeps the targets that pass the quality checks (filters.py),
splits them into train/dev/test by case (splits.json), cuts one flac clip per span from the hearing's mp3,
and writes NeMo manifests <root>/manifests/{train,dev,test}_manifest.jsonl, which stage 4 trains on.
Also writes the kept spans to <root>/proc/{train,dev,test}.jsonl (the data/proc files of the published dataset).
With --published the published dataset's spans are used instead of <root>/targets.
Run: python -m sc_asr.stage_3_process.create_and_filter_manifest ~/sc_asr_data
"""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import filters

SPLITS = Path(__file__).resolve().parent / "splits.json"   # which case groups are dev and test
NED_MAX = {"train": 0.15, "dev": 0.15, "test": 0.20}       # the test band is wider on purpose
CLEAN_MAX = 0.02                                           # clean: NED below this
SAMPLE_RATE = 16000
ALLOWED = set("abcdefghijklmnopqrstuvwxyz' ")               # the Conformer's characters
PUBLISHED = "AnandTharad/Legal-ASR"


def load_splits(hearing_ids, path=SPLITS):
    """hearing -> split and hearing -> case group, plus the excluded hearings.
    Hearings of the same case share a group, so a case is never in two splits."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    merge = cfg.get("merge", {})
    dev, test = set(cfg.get("dev", [])), set(cfg.get("test", []))
    split_of, group_of = {}, {}
    for h in hearing_ids:
        prefix = h.split("_")[0]
        group = merge.get(prefix, prefix)       # e.g. two cases heard together
        group_of[h] = group
        split_of[h] = "test" if group in test else "dev" if group in dev else "train"
    return split_of, group_of, dict(cfg.get("exclude", {}))


def own_spans(root):
    """Spans from this run's targets (stage 2), filtered. Returns {split: [span, ...]}."""
    rows = []
    for p in sorted((Path(root) / "targets").glob("*.jsonl")):
        rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"no targets under {Path(root) / 'targets'}; run stage 2 first")

    split_of, _, excluded = load_splits(sorted({r["hearing_id"] for r in rows}))
    spans = {s: [] for s in NED_MAX}
    dropped = {}
    for r in rows:
        h = r["hearing_id"]
        if h in excluded:
            dropped["excluded hearing"] = dropped.get("excluded hearing", 0) + 1
            continue
        split = split_of[h]
        keep, reason, score = filters.assess(r, NED_MAX[split])
        if not keep:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        spans[split].append({"span_id": r["span_id"], "hearing_id": h,
                             "start_s": r["start_s"], "duration_s": r["duration_s"],
                             "text": r["target"].strip(),
                             "clean": score is not None and score < CLEAN_MAX})
    for s in spans.values():
        s.sort(key=lambda x: x["span_id"])
    print(f"  kept {sum(map(len, spans.values()))} spans; dropped: {dropped or 'none'}")
    return spans


def published_spans():
    """Spans from the published dataset on Hugging Face (data/proc: already filtered and split)."""
    from huggingface_hub import hf_hub_download
    spans = {}
    for s in ("train", "dev", "test"):
        path = hf_hub_download(PUBLISHED, f"data/proc/{s}.jsonl", repo_type="dataset")
        spans[s] = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return spans


def cut(src, dest, start_s, duration_s):
    """One clip out of the long recording, as 16 kHz mono flac. Skips if it exists."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 512:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp.flac")
    r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                        "-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}", "-i", str(src),
                        "-ac", "1", "-ar", str(SAMPLE_RATE), str(tmp)])
    if r.returncode != 0:
        return False
    tmp.rename(dest)
    return True


def run(root, published=False, workers=None):
    """Write the manifests. Returns the number of clips that failed to cut."""
    root = Path(root)
    spans = published_spans() if published else own_spans(root)
    if not published:                                       # the kept spans, as published in data/proc
        (root / "proc").mkdir(parents=True, exist_ok=True)
        for split, rows in spans.items():
            (root / "proc" / f"{split}.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    items = [(split, r) for split, rows in spans.items() for r in rows]
    hearings = sorted({r["hearing_id"] for _, r in items})

    # checks before any work: the model can write every target, no case is in two splits, all mp3s exist
    for _, r in items:
        bad = set(r["text"]) - ALLOWED
        if bad:
            raise SystemExit(f"{r['span_id']}: characters {sorted(bad)} "
                             f"are not in the model's alphabet: {r['text'][:80]!r}")
    _, group_of, _ = load_splits(hearings)
    splits_of_group = {}
    for split, r in items:
        splits_of_group.setdefault(group_of[r["hearing_id"]], set()).add(split)
    mixed = {g: s for g, s in splits_of_group.items() if len(s) > 1}
    if mixed:
        raise SystemExit(f"case groups in more than one split: {mixed}")
    missing = [h for h in hearings if not (root / "audio_raw" / f"{h}.mp3").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} hearing(s) have no mp3 in {root / 'audio_raw'}: {missing[:3]} ... "
                         f"run stage 1 first")

    # cut the clips, in parallel
    def clip_of(r):
        return root / "clips" / r["hearing_id"] / f"{r['span_id']}.flac"

    def cut_one(item):
        _, r = item
        return cut(root / "audio_raw" / f"{r['hearing_id']}.mp3", clip_of(r),
                   float(r["start_s"]), float(r["duration_s"]))

    print(f"  cutting {len(items)} clips from {len(hearings)} hearings ...", flush=True)
    with ThreadPoolExecutor(workers or os.cpu_count() or 4) as pool:
        ok = list(pool.map(cut_one, items))

    # one manifest per split: the three fields NeMo needs, plus clean (for evaluate.py) and span_id
    out_dir = root / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        lines = []
        for (s, r), cut_ok in zip(items, ok):
            if s == split and cut_ok:
                lines.append({"audio_filepath": clip_of(r).as_posix(), "duration": round(float(r["duration_s"]), 3),
                              "text": r["text"], "clean": int(bool(r.get("clean", True))),
                              "span_id": r["span_id"]})
        (out_dir / f"{split}_manifest.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        print(f"  {split:5} {len(lines):6} clips  {sum(x['duration'] for x in lines) / 3600:6.2f} h"
              f"  -> {out_dir / (split + '_manifest.jsonl')}")
    failed = ok.count(False)
    print(f"  {failed} clips failed to cut" if failed else "  all clips cut")
    return failed


if __name__ == "__main__":
    import argparse
    import sys
    parser = argparse.ArgumentParser(
        description="Filter the targets in <root>/targets, split them by case, cut a 16 kHz flac clip "
                    "per span from <root>/audio_raw, and write NeMo manifests to <root>/manifests.")
    parser.add_argument("root", help="data folder")
    parser.add_argument("--published", action="store_true",
                        help="use the published dataset's spans instead of <root>/targets")
    parser.add_argument("--workers", type=int, default=None, help="parallel ffmpeg jobs (default: CPU count)")
    args = parser.parse_args()
    sys.exit(1 if run(args.root, args.published, args.workers) else 0)
