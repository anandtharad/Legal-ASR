"""
Hallucination detection for an attention encoder-decoder ASR model.

Why this exists at all: in an AED the decoder is a language model
with cross-attention. When the encoder output carries little
information -- silence, music, crosstalk, out-of-domain audio --
cross-attention contributes nothing and the decoder degenerates into
pure LM sampling. It loops, or emits training-set boilerplate.

A CTC decoder emits one label per frame and physically cannot do
this. RNN-T loops are bounded per frame. This whole module is the
tax paid for the accuracy of an attention decoder.

Note deliberately absent from generation: repetition_penalty and
no_repeat_ngram_size. Real speech contains genuine repetition, and
n-gram blocking silently corrupts it. We let the model loop, then
detect it and route the interval to a fallback model. Detection is
recoverable; corrupted decoding is not.
"""

import math
import re

_WHITESPACE = re.compile(r"\s+")


# ============================================================
# Small numeric helpers
# ============================================================

def safe_mean(values):
    return float(sum(values) / len(values)) if values else 0.0


def percentile(values, p):
    if not values:
        return 0.0

    values = sorted(values)
    k = (len(values) - 1) * p / 100.0
    f, c = math.floor(k), math.ceil(k)

    if f == c:
        return float(values[int(k)])

    return float(values[f] * (c - k) + values[c] * (k - f))


# ============================================================
# Token repetition metrics
# ============================================================

def token_repetition_metrics(token_ids):
    n = len(token_ids)

    empty = {
        "unique_ratio": 0.0,
        "repeat_2gram_ratio": 0.0,
        "repeat_3gram_ratio": 0.0,
        "repeat_4gram_ratio": 0.0,
        "longest_same_token_run": 0,
        "best_cycle_length": 0,
        "best_cycle_repetitions": 0,
        "best_cycle_tokens": 0,
        "best_cycle_fraction": 0.0,
    }

    if n == 0:
        return empty

    def repeated_ngram_ratio(k):
        """Fraction of POSITIONS that participate in a repeated
        k-gram (not the fraction of distinct k-grams)."""
        if n < k:
            return 0.0

        grams = [tuple(token_ids[i : i + k]) for i in range(n - k + 1)]

        counts = {}
        for gram in grams:
            counts[gram] = counts.get(gram, 0) + 1

        return sum(c for c in counts.values() if c > 1) / len(grams)

    longest_run = current_run = 1
    for i in range(1, n):
        if token_ids[i] == token_ids[i - 1]:
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 1

    # --------------------------------------------------------
    # Repeating-cycle detection.
    #
    # Anchored at the END of the sequence, which is where loops
    # live. For each candidate period, count how many times the
    # trailing block repeats backwards.
    #
    # Selection is by COVERAGE (cycle_len * repetitions), not by
    # repetition count. Those two trade off inversely -- a short
    # period gets many repetitions, a long period gets few -- so
    # maximising the count picks the wrong period whenever a loop
    # happens to end in a run of identical tokens.
    #
    # Example: [A B B B B B B B B B] x 3, n = 30.
    #   cycle_len 10 -> reps 3, coverage 30, fraction 1.00
    #   cycle_len  1 -> reps 9, coverage  9, fraction 0.30
    # Counting repetitions picks length 1, which the >= 2 guard in
    # detect_hallucination then excuses entirely. A 100%-degenerate
    # chunk passes as clean.
    #
    # Tie-break on the SHORTER period, so a period-2 loop is
    # reported as period 2 rather than as period 4 or 6 with the
    # same coverage.
    # --------------------------------------------------------

    best_cycle_length = 0
    best_cycle_repetitions = 0
    best_cycle_tokens = 0

    for cycle_len in range(1, min(20, n // 2) + 1):
        repetitions = 1

        while (repetitions + 1) * cycle_len <= n:
            start = n - (repetitions + 1) * cycle_len
            previous_start = n - repetitions * cycle_len

            if (
                token_ids[start : start + cycle_len]
                == token_ids[previous_start : previous_start + cycle_len]
            ):
                repetitions += 1
            else:
                break

        if repetitions < 2:
            continue

        tokens = cycle_len * repetitions

        if tokens > best_cycle_tokens or (
            tokens == best_cycle_tokens and cycle_len < best_cycle_length
        ):
            best_cycle_tokens = tokens
            best_cycle_repetitions = repetitions
            best_cycle_length = cycle_len

    return {
        "unique_ratio": len(set(token_ids)) / n,
        "repeat_2gram_ratio": repeated_ngram_ratio(2),
        "repeat_3gram_ratio": repeated_ngram_ratio(3),
        "repeat_4gram_ratio": repeated_ngram_ratio(4),
        "longest_same_token_run": longest_run,
        "best_cycle_length": best_cycle_length,
        "best_cycle_repetitions": best_cycle_repetitions,
        "best_cycle_tokens": best_cycle_tokens,
        "best_cycle_fraction": best_cycle_tokens / n,
    }


# ============================================================
# Hallucination rules
# ============================================================

def detect_hallucination(
    text,
    repetition,
    min_cycle_tokens=16,
    min_cycle_fraction=0.70,
    min_word_run=8,
):
    """
    Thresholds are deliberately conservative. A false positive
    deletes ~26 seconds of real speech from the transcript. A false
    negative leaves repeated garbage that a human or a downstream LM
    can spot. Under-triggering is the cheaper error, so every rule
    requires several conditions at once.
    """
    reasons = []
    normalized = _WHITESPACE.sub(" ", text.strip())

    if not normalized:
        reasons.append("empty_transcript")

    # Gate on total looped tokens and coverage rather than on a
    # repetition count, which implicitly assumed short periods.
    if (
        repetition["best_cycle_length"] >= 2
        and repetition["best_cycle_tokens"] >= min_cycle_tokens
        and repetition["best_cycle_fraction"] >= min_cycle_fraction
    ):
        reasons.append("strong_token_cycle")

    if repetition["unique_ratio"] < 0.08 and repetition["repeat_3gram_ratio"] > 0.80:
        reasons.append("extreme_token_repetition")

    words = normalized.split()

    if len(words) >= 12:
        max_same_word_run = current_run = 1

        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                current_run += 1
                max_same_word_run = max(max_same_word_run, current_run)
            else:
                current_run = 1

        if max_same_word_run >= min_word_run:
            reasons.append("repeated_word_run")

    return len(reasons) > 0, reasons
