"""
The quality checks a target must pass before it is used for training. Used by create_and_filter_manifest.py.
A span is dropped, checked in this order, if its target is:
  empty;  faster than 8 words a second;  a model loop (a phrase repeated 6+ times covering 30%+ of it);
  contains a digit;  has no transcript window;  or differs too much from its transcript window
  (NED above the limit: 0.15 for train and dev, 0.20 for test).
"""

from .. import textnorm

MAX_WORDS_PER_SECOND = 8.0
LOOP_REPEATS = 6       # a phrase repeated this many times in a row ...
LOOP_SHARE = 0.30      # ... and covering this share of the words is a model loop


def ned(ref, hyp):
    """Normalised edit distance: character edits divided by the longer text (0 = same, 1 = nothing shared)."""
    r, h = textnorm.scoring(ref or ""), textnorm.scoring(hyp or "")
    if not r and not h:
        return None
    if not r:
        return 1.0
    return textnorm.edit_distance(r, h) / max(len(r), len(h))


def repeats(words, n):
    """The most times an n-word phrase repeats back to back."""
    best = run = 1
    i = 0
    while i + 2 * n <= len(words):
        if words[i:i + n] == words[i + n:i + 2 * n]:
            run += 1
            best = max(best, run)
            i += n
        else:
            run = 1
            i += 1
    return best if len(words) >= n else 0


def is_loop(words):
    """True if a 1-, 2- or 3-word phrase repeats 6+ times in a row and covers 30%+ of the words."""
    best = (1, 0.0)
    for n in (1, 2, 3):
        r = repeats(words, n)
        share = r * n / len(words)
        if r > best[0] or (r == best[0] and share > best[1]):
            best = (r, share)
    return best[0] >= LOOP_REPEATS and best[1] >= LOOP_SHARE


def assess(row, ned_max):
    """row: a target from step 2.5. Returns (keep, reason, ned)."""
    target = (row.get("target") or "").strip()
    reference = (row.get("reference") or "").strip()
    duration = float(row.get("duration_s") or 0.0)
    words = target.split()
    score = ned(reference, target)

    if not words:
        return False, "empty", score
    if duration > 0 and len(words) / duration > MAX_WORDS_PER_SECOND:
        return False, "too fast", score
    if is_loop(words):
        return False, "loop", score
    if any(c.isdigit() for c in target):
        return False, "digit", score
    if not textnorm.scoring(reference):
        return False, "no reference", score
    if score is not None and score > ned_max:
        return False, "ned too high", score
    return True, "keep", score
