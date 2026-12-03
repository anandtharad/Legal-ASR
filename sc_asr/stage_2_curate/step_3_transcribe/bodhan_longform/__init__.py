"""Long-form transcription for bodhan-ai/indic-transcribe-core."""

from .align import find_best_overlap, normalize_for_matching, word_similarity
from .diagnostics import detect_hallucination, token_repetition_metrics
from .fallback import (
    FallbackResult,
    decide_mode,
    dummy_fallback_api,
    run_chunk_fallback,
    run_file_fallback,
)
from .metrics import RunMetrics
from .stitch import stitch_transcripts

__all__ = [
    "find_best_overlap",
    "normalize_for_matching",
    "word_similarity",
    "detect_hallucination",
    "token_repetition_metrics",
    "FallbackResult",
    "decide_mode",
    "dummy_fallback_api",
    "run_chunk_fallback",
    "run_file_fallback",
    "RunMetrics",
    "stitch_transcripts",
]
