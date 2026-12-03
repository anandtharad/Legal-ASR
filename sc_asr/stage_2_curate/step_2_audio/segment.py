"""
Splits each 16 kHz wav into speech spans of 1-20 s, written to <root>/spans/<id>.json.
Step 2.3 transcribes each span with the ASR models; the spans become the training utterances.
Run: python -m sc_asr.stage_2_curate.step_2_audio.segment ~/sc_asr_data
How it works, with diagrams: SEGMENT.md in this folder. In short:
  1. Silero VAD finds the speech regions (pauses under 300 ms stay inside a region).
  2. Regions up to 20 s are kept whole.
  3. Longer regions are cut into pieces of about 15 s, each cut placed in the best pause near
     its ideal position. If there is no pause, the cut goes at the quietest moment.
  4. Pieces under 1 s are dropped.
"""

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
MAX_SPAN_S = 15.0      # aim for spans of about this length
HARD_MAX_S = 20.0      # regions longer than this must be split
MIN_SPAN_S = 1.0       # shorter spans are dropped
MIN_SILENCE_MS = 300   # VAD: shorter pauses stay inside a region
SPEECH_PAD_MS = 120    # VAD: each region is padded by this much

# Pauses inside a long region are found by re-running the VAD more and more sensitively.
SPLIT_VAD_TIERS = (
    dict(threshold=0.50, neg_threshold=0.35, min_silence_duration_ms=200,
         min_speech_duration_ms=150, speech_pad_ms=0),
    dict(threshold=0.60, neg_threshold=0.45, min_silence_duration_ms=120,
         min_speech_duration_ms=100, speech_pad_ms=0),
    dict(threshold=0.70, neg_threshold=0.50, min_silence_duration_ms=80,
         min_speech_duration_ms=80, speech_pad_ms=0),
)
MIN_PAUSE_MS = 90               # a shorter gap can be inside a word ("a-ppeal")
SEARCH_FRACTION = 0.40          # look for a pause up to 40% of a piece either side of the ideal cut
VAD_BONUS = 0.35                # prefer a VAD pause over an equally good quiet patch
NEAR_QUIETEST_DB = 3.0          # no pause: frames this close to the quietest count as tied
FRAME_MS, HOP_MS = 25, 5        # loudness is measured on 25 ms frames every 5 ms
# "Quiet" is set per recording: a little above its noise floor, well below its speech.
QUIET_MARGIN_MIN_DB, QUIET_MARGIN_MAX_DB = 3.0, 10.0
QUIET_MARGIN_SNR_FRACTION = 0.25
QUIET_BELOW_SPEECH_DB = 12.0
FORCED = "forced_in_speech"     # a cut made where there was no pause


@dataclass
class Span:
    span_id: str
    hearing_id: str
    start_s: float
    end_s: float

    @property
    def duration_s(self):
        return self.end_s - self.start_s


def load_silero():
    """The Silero VAD model and its get_speech_timestamps function."""
    from silero_vad import get_speech_timestamps, load_silero_vad
    return load_silero_vad(), get_speech_timestamps


# ---------------------------------------------------------------- loudness

def db(x):
    return 20.0 * math.log10(max(float(x), 1e-12))


def frame_rms(audio, sr):
    """Loudness (RMS) of 25 ms frames every 5 ms. Returns (rms per frame, hop, frame length) in samples."""
    window = max(1, int(FRAME_MS * sr / 1000))           # 400 samples
    hop = max(1, int(HOP_MS * sr / 1000))                # 80 samples
    if len(audio) < window:                              # shorter than one frame: one value
        return np.array([float(np.sqrt(np.mean(audio ** 2) + 1e-12))]), hop, max(1, len(audio))
    count = 1 + (len(audio) - window) // hop
    # Running total of squared samples: each frame's energy is the difference of two totals.
    total = np.empty(len(audio) + 1, dtype=np.float64)
    total[0] = 0.0
    np.cumsum(np.square(audio, dtype=np.float64), out=total[1:])
    starts = np.arange(count) * hop
    energy = total[starts + window] - total[starts]
    return np.sqrt(np.maximum(energy, 0.0) / window + 1e-12), hop, window


def block_rms(audio, sr):
    """Loudness (RMS) of back-to-back 25 ms blocks, and the block length in samples."""
    n = max(1, int(FRAME_MS * sr / 1000))
    usable = (len(audio) // n) * n
    if usable < n:
        return np.array([float(np.sqrt(np.mean(audio ** 2) + 1e-12))]), n
    blocks = audio[:usable].reshape(-1, n)
    return np.sqrt(np.einsum("ij,ij->i", blocks, blocks, dtype=np.float64) / n + 1e-12), n


def noise_and_speech_db(audio, sr, regions):
    """This recording's noise floor and speech level in dB: noise from the quietest 5% of the
    blocks between the VAD regions, speech from the loudest 5% of the blocks inside them."""
    rms, n = block_rms(audio, sr)
    if regions:
        inside_region = np.zeros(len(rms), dtype=bool)
        for r in regions:
            a = int(float(r["start"]) * sr) // n
            b = int(np.ceil(float(r["end"]) * sr / n))
            inside_region[max(0, a):min(len(rms), max(0, b))] = True
        # only the stretch from the first region to the last (leading and trailing dead air is ignored)
        lo = max(0, min(int(float(regions[0]["start"]) * sr) // n, len(rms) - 1))
        hi = min(len(rms), int(np.ceil(float(regions[-1]["end"]) * sr / n)))
        if hi > lo:
            stretch, inside = rms[lo:hi], inside_region[lo:hi]
            speech, gaps = stretch[inside], stretch[~inside]
            if speech.size >= 10 and gaps.size >= 10:
                return db(np.percentile(gaps, 5)), db(np.percentile(speech, 95))
            if speech.size >= 10:                         # hardly any gaps: noise from the quietest blocks
                return db(np.percentile(stretch, 5)), db(np.percentile(speech, 95))
    return db(np.percentile(rms, 5)), db(np.percentile(rms, 95))   # no usable regions: whole file


def quiet_level_db(audio, sr, regions):
    """Below this level a frame counts as a pause: 3-10 dB above the noise floor (a quarter of the
    gap between noise and speech), and never closer than 12 dB to the speech level."""
    noise, speech = noise_and_speech_db(audio, sr, regions)
    margin = min(QUIET_MARGIN_MAX_DB, max(QUIET_MARGIN_MIN_DB, QUIET_MARGIN_SNR_FRACTION * (speech - noise)))
    return round(min(noise + margin, speech - QUIET_BELOW_SPEECH_DB), 1)


# ---------------------------------------------------------------- pauses

def vad_pauses(chunk, sr, vad, want):
    """Gaps between speech stamps from increasingly sensitive VAD runs; stops once there are `want`
    gaps of at least 90 ms. Returns (start, end, "vad_silence") in samples."""
    import torch
    model, get_speech_timestamps = vad
    wav = torch.from_numpy(np.ascontiguousarray(chunk, dtype=np.float32))
    out = []
    for tier in SPLIT_VAD_TIERS:
        try:
            stamps = get_speech_timestamps(wav, model, sampling_rate=sr, return_seconds=False, **tier)
        except Exception:
            continue
        for left, right in zip(stamps, stamps[1:]):
            a, b = int(left["end"]), int(right["start"])
            if b > a:
                out.append((a, b, "vad_silence"))
        long_enough = sum(1 for a, b, _ in out if (b - a) * 1000.0 / sr >= MIN_PAUSE_MS)
        if long_enough >= want:
            break
    return out


def quiet_stretches(chunk, sr, quiet_db):
    """Runs of consecutive frames below the quiet level. Returns (start, end, "low_energy") in samples."""
    rms, hop, window = frame_rms(chunk, sr)
    quiet = rms < 10.0 ** (quiet_db / 20.0)
    out, k = [], 0
    while k < len(quiet):
        if not quiet[k]:
            k += 1
            continue
        m = k                                             # extend to the end of this quiet run
        while m + 1 < len(quiet) and quiet[m + 1]:
            m += 1
        out.append((k * hop, min(m * hop + window, len(chunk)), "low_energy"))
        k = m + 1
    return out


def find_pauses(chunk, sr, quiet_db, vad, want):
    """Every candidate cut point in a region: VAD gaps first, then quiet stretches."""
    return (vad_pauses(chunk, sr, vad, want) if vad is not None else []) + quiet_stretches(chunk, sr, quiet_db)


def pause_score(quiet_ms, centre, ideal, half_window, source):
    """Higher is better: a longer pause (counted up to 600 ms), closer to the ideal cut, found by the VAD."""
    score = min(quiet_ms, 600.0) / 600.0 - 0.8 * abs(centre - ideal) / half_window
    if source == "vad_silence":
        score += VAD_BONUS
    if quiet_ms < MIN_PAUSE_MS:
        score -= 1.0                                      # probably inside a word
    return score


def best_pause(pauses, low, high, ideal, sr):
    """The best pause between samples `low` and `high`, as (cut sample, source), or None. The cut goes
    in the middle of the pause (of its part inside the window, if it only partly overlaps)."""
    min_quiet = int(MIN_PAUSE_MS * sr / 1000)
    half_window = max(1.0, (high - low) / 2.0)
    best = None
    for a, b, source in pauses:
        centre, length = (a + b) // 2, b - a
        if not low <= centre <= high:
            a, b = max(a, low), min(b, high)              # keep only the part inside the window
            if b - a < min_quiet:
                continue
            centre, length = (a + b) // 2, b - a
        score = pause_score(length * 1000.0 / sr, centre, ideal, half_window, source)
        if best is None or score > best[0]:
            best = (score, centre, source)
    return None if best is None else (int(best[1]), best[2])


def quietest_point(rms, hop, low, high, ideal):
    """No pause at all: the frame nearest the ideal cut among the quietest ones (within 3 dB)."""
    first = max(0, min(low // hop, len(rms) - 1))
    last = max(first + 1, min(high // hop, len(rms)))
    level = 20 * np.log10(np.maximum(rms[first:last], 1e-12))
    tied = np.flatnonzero(level <= level.min() + NEAR_QUIETEST_DB)
    pick = tied[np.argmin(np.abs((first + tied) * hop - ideal))]
    cut = int((first + int(pick)) * hop)
    return min(max(cut, low), max(low, high)), FORCED


# ---------------------------------------------------------------- splitting

def piece_counts(n, sr):
    """How many pieces to try for a region of n samples: from pieces of about 15 s (fewer if that would
    make pieces under 1 s) down to the fewest pieces of at most 20 s."""
    min_n, max_n = int(MIN_SPAN_S * sr), int(HARD_MAX_S * sr)
    target = max(2, math.ceil(n / max(1, int(MAX_SPAN_S * sr))))
    fewest = max(2, math.ceil(n / max_n))
    while target > fewest and n / target < min_n:
        target -= 1
    return target, fewest


def place_cuts(pieces, n, sr, pauses, rms, hop):
    """Cut points that split n samples into `pieces`, as [(sample, source)], placed one after another."""
    min_n, max_n = int(MIN_SPAN_S * sr), int(HARD_MAX_S * sr)
    cuts = []
    for k in range(1, pieces):
        ideal = int(round(k * n / pieces))                # where the cut would go for equal pieces
        reach = int(SEARCH_FRACTION * n / pieces)
        prev = cuts[-1][0] if cuts else 0
        left = pieces - k                                 # pieces still to come after this cut
        # allowed: every piece (this one and the rest) stays between 1 s and 20 s
        allowed_lo = max(prev + min_n, n - max_n * left)
        allowed_hi = min(prev + max_n, n - min_n * left)
        # preferred: within reach of the ideal point
        near_lo, near_hi = max(allowed_lo, ideal - reach), min(allowed_hi, ideal + reach)

        cut = best_pause(pauses, near_lo, near_hi, ideal, sr) if near_hi > near_lo else None
        if cut is None and (near_lo, near_hi) != (allowed_lo, allowed_hi) and allowed_hi > allowed_lo:
            cut = best_pause(pauses, allowed_lo, allowed_hi, ideal, sr)
        if cut is None:
            low, high = (allowed_lo, allowed_hi) if allowed_hi > allowed_lo else (near_lo, max(near_lo + 1, near_hi))
            cut = quietest_point(rms, hop, low, high, ideal)
        cuts.append(cut)
    return cuts


def split_long(start, end, audio, sr, quiet_db, vad):
    """A region as [(start_s, end_s)]: whole if at most 20 s, else pieces of about 15 s cut at pauses."""
    if end - start <= HARD_MAX_S:
        return [(start, end)]
    chunk = np.ascontiguousarray(audio[int(start * sr):int(end * sr)], dtype=np.float32)
    n = len(chunk)
    target, fewest = piece_counts(n, sr)
    pauses = find_pauses(chunk, sr, quiet_db, vad, want=target - 1)
    rms, hop, _ = frame_rms(chunk, sr)

    # Fewer, longer pieces are better than a cut through speech: try from `target` down to `fewest`,
    # stop at the first with no forced cut, else keep the one with the fewest.
    best = None
    for pieces in range(target, fewest - 1, -1):
        cuts = place_cuts(pieces, n, sr, pauses, rms, hop)
        forced = sum(1 for _, source in cuts if source == FORCED)
        if best is None or forced < best[0]:
            best = (forced, cuts)
        if forced == 0:
            break

    bounds = [0] + [sample for sample, _ in best[1]] + [n]
    return [(start + bounds[i] / sr, start + bounds[i + 1] / sr) for i in range(len(bounds) - 1)]


def segment_file(wav_path, hearing_id, model=None, get_speech_timestamps=None):
    """One wav -> list of Span."""
    import torch
    if model is None:
        model, get_speech_timestamps = load_silero()

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{wav_path} is {sr} Hz; run prep.py first")

    regions = get_speech_timestamps(torch.from_numpy(audio), model, sampling_rate=sr,     # 1. speech regions
                                    min_silence_duration_ms=MIN_SILENCE_MS,
                                    speech_pad_ms=SPEECH_PAD_MS, return_seconds=True)
    quiet_db = quiet_level_db(audio, sr, regions)                                        # 2. this recording's quiet level
    spans = []
    for region in regions:                                                               # 3. split long regions
        for a, b in split_long(float(region["start"]), float(region["end"]), audio, sr,
                               quiet_db, (model, get_speech_timestamps)):
            if b - a >= MIN_SPAN_S:                                                      # 4. drop pieces under 1 s
                spans.append(Span(f"{hearing_id}_{len(spans):06d}", hearing_id, round(a, 3), round(b, 3)))
    return spans


def run(root, hearing_ids=None):
    """Segment every wav under <root>/audio_16k into <root>/spans/<id>.json."""
    root = Path(root)
    out_dir = root / "spans"
    out_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted((root / "audio_16k").glob("*.wav"))
    if hearing_ids:
        wavs = [w for w in wavs if w.stem in hearing_ids]

    model, get_speech_timestamps = load_silero()
    total_spans = total_s = 0
    for wav in wavs:
        out = out_dir / f"{wav.stem}.json"
        if out.exists():                                     # already segmented: reuse
            spans = [Span(**d) for d in json.loads(out.read_text())]
            state = "skip"
        else:
            spans = segment_file(wav, wav.stem, model, get_speech_timestamps)
            out.write_text(json.dumps([asdict(s) for s in spans], indent=1))
            state = " ok"
        speech = sum(s.duration_s for s in spans)
        total_spans += len(spans)
        total_s += speech
        print(f"  [{state}] {wav.stem:26} {len(spans):5} spans  {speech / 60:6.1f} min of speech",
              flush=True)
    print(f"\n  {total_spans} spans, {total_s / 3600:.2f} h of speech")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Split each wav in <root>/audio_16k into speech spans of 1-20 s "
                    "(Silero VAD), written to <root>/spans/<id>.json.")
    parser.add_argument("root", help="data folder holding <root>/audio_16k/*.wav")
    parser.add_argument("--hearings", nargs="*", help="only these hearing ids (default: all)")
    args = parser.parse_args()
    run(args.root, args.hearings)
