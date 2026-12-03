"""
Fallback transcription for intervals the primary model degenerated
on.

Modes:

  chunk  -- call the fallback on each flagged interval only.
  file   -- call the fallback on the whole file, keep both.
  auto   -- chunk, escalating to file past a duration threshold.
  none   -- report flagged intervals, do nothing.

Providers are registered in PROVIDERS at the bottom. All of them
satisfy the same contract:

    api(audio, sr, lang, start_seconds, end_seconds, **kw)
        -> FallbackResult

`audio` is a 1-D float32 numpy array at `sr` Hz covering the
interval. Nothing upstream cares which provider produced the text.
"""

import io
import os
import time
from dataclasses import dataclass, field

SARVAM_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_MODEL = "saaras:v3"

# Sarvam's synchronous REST endpoint accepts audio UNDER 30 seconds.
# Chunks are exactly 30.0s, which sits on the boundary, so trim a
# little before sending. 0.5s off a 30s chunk costs nothing here:
# the 4s overlap with the next chunk already covers the tail.
SARVAM_MAX_SECONDS = 29.5


@dataclass
class FallbackResult:
    text: str
    model: str
    rtt_seconds: float
    ok: bool = True
    error: str = ""
    meta: dict = field(default_factory=dict)


# ============================================================
# Audio helpers
# ============================================================

def to_wav_bytes(audio, sr):
    """In-memory 16-bit PCM WAV. Avoids touching disk per call."""
    import numpy as np
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(audio, dtype="float32"), sr,
             format="WAV", subtype="PCM_16")
    buffer.seek(0)
    return buffer


def write_temp_wav(audio, sr, path=None):
    """For providers that need a real file. Caller deletes it."""
    import tempfile

    import soundfile as sf

    if path is None:
        handle, path = tempfile.mkstemp(suffix=".wav")
        os.close(handle)

    sf.write(path, audio, sr)
    return path


# ============================================================
# Dummy provider
# ============================================================

def dummy_fallback_api(audio, sr, lang, start_seconds, end_seconds, **kwargs):
    """Placeholder. Exercises the plumbing without spending credits."""
    t0 = time.perf_counter()
    duration = end_seconds - start_seconds
    time.sleep(min(0.05, duration * 0.002))

    return FallbackResult(
        text=f"<<FALLBACK {start_seconds:.2f}-{end_seconds:.2f}s "
             f"lang={lang} dur={duration:.2f}s>>",
        model="dummy",
        rtt_seconds=time.perf_counter() - t0,
        meta={"samples": len(audio), "sample_rate": sr},
    )


# ============================================================
# Sarvam Saaras v3 (synchronous REST)
# ============================================================

def sarvam_fallback_api(
    audio,
    sr,
    lang,
    start_seconds,
    end_seconds,
    api_key=None,
    mode="transcribe",
    model=SARVAM_MODEL,
    timeout=60,
    max_retries=2,
    **kwargs,
):
    """
    Saaras v3 via POST /speech-to-text.

    Auth is the `api-subscription-key` header, not a bearer token.
    `language_code` is BCP-47 with region, so "kn" becomes "kn-IN".

    The synchronous endpoint takes audio under 30 seconds, which is
    exactly the chunk-level use case. Whole-file fallback needs the
    Batch API instead -- see sarvam_batch_note().

    Worth knowing about this pairing: Saaras is also an attention
    model, so it can loop on the same non-speech that made the
    primary loop. It is a second opinion, not an independent failure
    mode. If the flagged intervals turn out to be mostly music and
    silence rather than hard speech, a CTC or RNN-T system is the
    better fallback -- frame-synchronous decoding cannot loop by
    construction, so it emits little or nothing instead of a
    confident hallucination.
    """
    import requests

    t0 = time.perf_counter()

    key = api_key or os.environ.get("SARVAM_API_KEY")
    if not key:
        return FallbackResult(
            "", model, time.perf_counter() - t0, ok=False,
            error="SARVAM_API_KEY not set",
        )

    duration = end_seconds - start_seconds
    truncated = 0.0

    if duration > SARVAM_MAX_SECONDS:
        audio = audio[: int(SARVAM_MAX_SECONDS * sr)]
        truncated = duration - SARVAM_MAX_SECONDS

    language_code = lang if "-" in lang else f"{lang}-IN"
    last_error = ""

    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                SARVAM_URL,
                headers={"api-subscription-key": key},
                files={
                    "file": ("chunk.wav", to_wav_bytes(audio, sr), "audio/wav")
                },
                data={
                    "model": model,
                    "language_code": language_code,
                    "mode": mode,
                },
                timeout=timeout,
            )

            if response.status_code == 429 and attempt < max_retries:
                time.sleep(2 ** attempt)
                last_error = "rate limited"
                continue

            response.raise_for_status()
            payload = response.json()

            return FallbackResult(
                text=payload.get("transcript", "").strip(),
                model=model,
                rtt_seconds=time.perf_counter() - t0,
                meta={
                    "request_id": payload.get("request_id"),
                    "language_code": payload.get("language_code"),
                    "truncated_seconds": truncated,
                    "attempts": attempt + 1,
                },
            )

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    return FallbackResult(
        "", model, time.perf_counter() - t0, ok=False, error=last_error
    )


def sarvam_batch_note():
    return (
        "Sarvam's synchronous /speech-to-text endpoint accepts audio under "
        "30 seconds, so whole-file fallback needs its Batch API (files up to "
        "2 hours). Use --fallback-mode chunk with the sarvam provider, or "
        "point --fallback-api at a local model for file mode."
    )


# ============================================================
# Registry
# ============================================================

PROVIDERS = {
    "dummy": dummy_fallback_api,
    "sarvam": sarvam_fallback_api,
}


def get_provider(name):
    if name not in PROVIDERS:
        raise ValueError(
            f"unknown fallback provider {name!r}; "
            f"available: {', '.join(sorted(PROVIDERS))}"
        )
    return PROVIDERS[name]


# ============================================================
# Drivers
# ============================================================

def run_chunk_fallback(results, wav, sr, lang, api=dummy_fallback_api, **kwargs):
    """
    Fill in `fallback` on every flagged result.

    Runs BEFORE stitching, so the stitcher sees a resolved text per
    chunk and can decide how to splice it.
    """
    calls = []

    for result in results:
        if not result["fallback_required"]:
            continue

        start = int(round(result["start"] * sr))
        end = int(round(result["end"] * sr))

        fb = api(wav[start:end], sr, lang,
                 result["start"], result["end"], **kwargs)

        result["fallback"] = fb
        result["resolved_by"] = "fallback" if fb.ok else "unresolved"
        calls.append(fb)

    return calls


def run_file_fallback(wav, sr, lang, api=dummy_fallback_api, **kwargs):
    return api(wav, sr, lang, 0.0, len(wav) / sr, **kwargs)


def decide_mode(results, mode, file_threshold):
    """
    Resolve `auto` against the observed flag rate.

    Thresholds on the fraction of flagged AUDIO DURATION, not the
    fraction of chunks: a run of adjacent bad chunks matters more
    than the same count scattered across the file.
    """
    if mode != "auto":
        return mode, 0.0

    total = sum(r["duration"] for r in results) or 1.0
    flagged = sum(r["duration"] for r in results if r["fallback_required"])
    fraction = flagged / total

    return ("file" if fraction >= file_threshold else "chunk"), fraction
