"""
Downloads each hearing's transcript PDF and audio mp3 into <root>/transcripts and <root>/audio_raw.
Step 2.1 parses the PDFs; step 2.2 converts the mp3s to wav.
Run: python -m sc_asr.stage_1_fetch.fetch hearings.csv ~/sc_asr_data
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; sc-asr-curation)"}
RETRIES = 5


def download(url, dest):
    """Download url to dest. Returns 'skip' or 'ok', raises on failure."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    for attempt in range(RETRIES):
        try:
            # Ask only for the bytes we do not have yet.
            have = part.stat().st_size if part.exists() else 0
            headers = dict(HEADERS)
            if have:
                headers["Range"] = f"bytes={have}-"
            with requests.get(url, headers=headers, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                # 200 instead of 206 means the server sent the whole file again.
                mode = "ab" if r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            part.rename(dest)
            return "ok"
        except Exception as e:
            if attempt == RETRIES - 1:
                raise RuntimeError(f"{url}: {e}")
            time.sleep(3 * (attempt + 1))


def fetch_one(hearing, root, what):
    jobs = []
    if what in ("all", "transcripts"):
        jobs.append(("transcript", hearing.transcript_url,
                     root / "transcripts" / f"{hearing.hearing_id}.pdf"))
    if what in ("all", "audio"):
        jobs.append(("audio", hearing.audio_url,
                     root / "audio_raw" / f"{hearing.hearing_id}.mp3"))

    results = []
    for kind, url, dest in jobs:
        try:
            state = download(url, dest)
            detail = f"{dest.stat().st_size / 1e6:6.1f} MB"
        except Exception as e:
            state, detail = "FAIL", str(e)
        print(f"  [{state:>4}] {hearing.hearing_id:26} {kind:10} {detail}", flush=True)
        results.append(state)
    return results


def run(hearings, root, what="all", workers=6):
    """Download all hearings in parallel. Returns the number of failures."""
    root = Path(root)
    with ThreadPoolExecutor(workers) as pool:
        states = [s for batch in pool.map(lambda h: fetch_one(h, root, what), hearings)
                  for s in batch]
    failed = states.count("FAIL")
    print(f"\n  {states.count('ok')} downloaded, {states.count('skip')} skipped, "
          f"{failed} failed")
    return failed


if __name__ == "__main__":
    import argparse
    import sys
    from .catalog import load

    parser = argparse.ArgumentParser(
        description="Download the transcript PDF and audio mp3 of every hearing "
                    "in the CSV. Existing files are skipped and broken downloads "
                    "resume, so it is safe to run again after a failure.")
    parser.add_argument("csv", help="path to the assignment CSV")
    parser.add_argument("root", help="data folder; files go to "
                        "<root>/transcripts and <root>/audio_raw")
    parser.add_argument("--what", choices=["all", "audio", "transcripts"],
                        default="all", help="what to download (default: all)")
    parser.add_argument("--workers", type=int, default=6,
                        help="parallel downloads (default: 6)")
    args = parser.parse_args()

    failed = run(load(args.csv), args.root, args.what, args.workers)
    sys.exit(1 if failed else 0)
