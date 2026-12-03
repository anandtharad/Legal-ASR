"""
Converts each hearing's mp3 to 16 kHz mono wav in <root>/audio_16k, the format every ASR model reads.
segment.py (step 2.2) splits these wavs into speech spans; export (stage 3) cuts training clips from them.
Run: python -m sc_asr.stage_2_curate.step_2_audio.prep ~/sc_asr_data
"""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


@dataclass
class AudioStats:
    hearing_id: str
    duration_s: float
    speech_level_db: float   # loud frames (90th percentile)
    snr_db: float            # loud frames minus quiet frames (10th percentile)
    clipping_ratio: float    # share of samples at full scale


def convert(src, dest, max_seconds=None, start_seconds=0):
    """mp3 -> 16 kHz mono wav. A 60 Hz high-pass removes mains hum. Skips if dest exists.
    max_seconds / start_seconds keep only a window of the recording (used for quick tests)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp.wav")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src)]
    if start_seconds:
        cmd += ["-ss", str(int(start_seconds))]   # after -i: exact on VBR mp3
    if max_seconds:
        cmd += ["-t", str(int(max_seconds))]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-af", "highpass=f=60",
            "-c:a", "pcm_s16le", str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.rename(dest)
    return dest


def measure(wav, hearing_id):
    """Loudness and SNR of a recording, from the energy of 30 ms frames."""
    data, sr = sf.read(str(wav), dtype="float32")
    frame = int(sr * 0.03)
    frames = data[: len(data) // frame * frame].reshape(-1, frame)
    db = 20 * np.log10(np.maximum(np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)), 1e-10))
    quiet, loud = np.percentile(db, 10), np.percentile(db, 90)
    return AudioStats(
        hearing_id=hearing_id,
        duration_s=len(data) / sr,
        speech_level_db=round(float(loud), 2),
        snr_db=round(float(loud - quiet), 2),
        clipping_ratio=round(float(np.mean(np.abs(data) > 0.999)), 6),
    )


def run(root, hearing_ids=None, workers=4):
    """Convert every mp3 under <root>/audio_raw. Returns the number of failures."""
    root = Path(root)
    mp3s = sorted((root / "audio_raw").glob("*.mp3"))
    if hearing_ids:
        mp3s = [p for p in mp3s if p.stem in hearing_ids]

    def one(mp3):
        try:
            wav = convert(mp3, root / "audio_16k" / f"{mp3.stem}.wav")
            s = measure(wav, mp3.stem)
            print(f"  [ ok] {mp3.stem:26} {s.duration_s / 60:6.1f} min  SNR {s.snr_db:5.1f} dB"
                  + ("  CLIPPING" if s.clipping_ratio > 0.001 else ""), flush=True)
            return True
        except Exception as e:
            print(f"  [FAIL] {mp3.stem:26} {e}", flush=True)
            return False

    with ThreadPoolExecutor(workers) as pool:
        ok = list(pool.map(one, mp3s))
    print(f"\n  {sum(ok)} converted, {len(ok) - sum(ok)} failed")
    return len(ok) - sum(ok)


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Convert the downloaded mp3s to 16 kHz mono wav "
                    "(<root>/audio_raw -> <root>/audio_16k). Needs ffmpeg.")
    parser.add_argument("root", help="data folder holding <root>/audio_raw/*.mp3")
    parser.add_argument("--hearings", nargs="*", help="only these hearing ids (default: all)")
    parser.add_argument("--workers", type=int, default=4, help="parallel conversions (default: 4)")
    args = parser.parse_args()
    sys.exit(1 if run(args.root, args.hearings, args.workers) else 0)
