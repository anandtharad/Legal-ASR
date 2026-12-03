"""
Overlap alignment between consecutive chunk transcripts.

The model gives no timestamps, so the only way to know how much of
chunk k+1 duplicates chunk k is to align the decoded words.

Two strategies, tried in order:

  1. exact suffix/prefix       -- fast path, the common case
  2. semi-global DP alignment  -- handles substitutions, insertions
                                  and deletions in one O(m*n) pass

The DP replaces the old fuzzy-diagonal + local-search pair. The
diagonal could only model substitutions, so a single dropped word
shifted every later position and collapsed the alignment; local
search then brute-forced offsets to work around that. The DP handles
shifts and indels natively and costs ~1.3k word comparisons per seam
instead of ~38k.

Result of a successful alignment is a single integer `cut`: delete
current_words[:cut], keep the rest. Anything the alignment consumed
is duplicated audio (or decoder noise inside the overlap window) and
does not belong in the transcript.
"""

import re
import unicodedata
from functools import lru_cache

_WHITESPACE = re.compile(r"\s+")


# ============================================================
# Normalization
# ============================================================

def normalize_for_matching(text):
    """Collapse whitespace only. Surface form must survive, because
    the matched text is what ends up in the final transcript."""
    return _WHITESPACE.sub(" ", text.strip())


def _strip_edges(word):
    """
    Drop leading/trailing punctuation while keeping letters, marks
    and digits.

    Marks matter: Indic vowel signs and the virama are Unicode
    category Mn, which Python's \\w does NOT match. A naive
    punctuation strip removes a word-final vowel sign and silently
    changes the word. Testing the category directly is both correct
    and script-agnostic, which this model needs -- it covers 25
    languages across Devanagari, Bengali, Tamil, Telugu, Kannada,
    Malayalam, Ol Chiki and more.
    """
    start, end = 0, len(word)

    while start < end and unicodedata.category(word[start])[0] not in "LMN":
        start += 1

    while end > start and unicodedata.category(word[end - 1])[0] not in "LMN":
        end -= 1

    return word[start:end]


@lru_cache(maxsize=100_000)
def normalize_word(word):
    return unicodedata.normalize("NFC", _strip_edges(word.strip()))


# ============================================================
# Word similarity
# ============================================================

@lru_cache(maxsize=500_000)
def word_similarity(a, b):
    """
    Character-level similarity, but only ever WITHIN a single word.

    Exact word equality is too brittle -- ASR near-misses usually
    differ by one inflectional suffix or one vowel sign. Character
    alignment across whole transcripts is too loose, because Indic
    graphemes are multi-codepoint and character alignment matches
    fragments that are not linguistic units.
    """
    from difflib import SequenceMatcher

    a = normalize_word(a)
    b = normalize_word(b)

    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    return SequenceMatcher(None, a, b).ratio()


# ============================================================
# Exact overlap
# ============================================================

def find_exact_overlap(previous_words, current_words, min_words, max_words):
    """Longest exact suffix/prefix match. Descending, so the longest
    (and therefore least coincidental) match wins."""
    max_overlap = min(max_words, len(previous_words), len(current_words))

    for n in range(max_overlap, min_words - 1, -1):
        if previous_words[-n:] == current_words[:n]:
            return {
                "method": "exact",
                "cut": n,
                "aligned_pairs": n,
                "matched": n,
                "average_similarity": 1.0,
                "coverage": 1.0,
                "previous_start": len(previous_words) - n,
                "previous_end": len(previous_words),
            }

    return None


# ============================================================
# Semi-global DP alignment
# ============================================================

def dp_overlap(
    previous_words,
    current_words,
    min_matches=3,
    min_similarity=0.78,
    min_coverage=0.60,
    gap_penalty=-0.6,
    current_skip_penalty=-0.15,
):
    """
    Align a SUFFIX of previous_words against a PREFIX of
    current_words.

    Boundary conditions encode the timeline invariant:

      D[i][0] = 0                      skipping leading previous
                                       words is free -- only the
                                       suffix participates

      D[0][j] = j * skip_penalty       skipping leading current
                                       words is allowed but mildly
                                       penalised, so an alignment
                                       starting at word 0 is
                                       preferred over one starting
                                       15 words in

    The answer must consume previous_words to the end (row m), so we
    take argmax over D[m][j]. That j is the cut point.

    Match score is graded: 2*similarity - 1, so an exact word scores
    +1, a 50%-similar word scores 0, an unrelated word scores -1.
    Gaps cost a flat penalty, which is what makes the alignment stop
    at the true end of the overlap rather than running on.
    """
    m, n = len(previous_words), len(current_words)

    if m == 0 or n == 0:
        return None

    NONE, DIAG, UP, LEFT = 0, 1, 2, 3

    D = [[0.0] * (n + 1) for _ in range(m + 1)]
    P = [[NONE] * (n + 1) for _ in range(m + 1)]

    for j in range(1, n + 1):
        D[0][j] = j * current_skip_penalty
        P[0][j] = LEFT

    for i in range(1, m + 1):
        previous_word = previous_words[i - 1]

        for j in range(1, n + 1):
            similarity = word_similarity(previous_word, current_words[j - 1])

            best = D[i - 1][j - 1] + (2.0 * similarity - 1.0)
            move = DIAG

            up = D[i - 1][j] + gap_penalty
            if up > best:
                best, move = up, UP

            left = D[i][j - 1] + gap_penalty
            if left > best:
                best, move = left, LEFT

            D[i][j] = best
            P[i][j] = move

    best_j, best_score = 0, float("-inf")

    for j in range(1, n + 1):
        if D[m][j] > best_score:
            best_score, best_j = D[m][j], j

    if best_j == 0:
        return None

    # Traceback for alignment quality statistics.
    i, j = m, best_j
    similarities = []

    while i > 0 and j > 0:
        move = P[i][j]

        if move == DIAG:
            similarities.append(
                word_similarity(previous_words[i - 1], current_words[j - 1])
            )
            i -= 1
            j -= 1
        elif move == UP:
            i -= 1
        elif move == LEFT:
            j -= 1
        else:
            break

    if not similarities:
        return None

    aligned_pairs = len(similarities)
    matched = sum(s >= min_similarity for s in similarities)
    average_similarity = sum(similarities) / aligned_pairs
    coverage = matched / aligned_pairs

    if matched < min_matches:
        return None
    if average_similarity < min_similarity:
        return None
    if coverage < min_coverage:
        return None

    return {
        "method": "dp",
        "cut": best_j,
        "aligned_pairs": aligned_pairs,
        "matched": matched,
        "average_similarity": average_similarity,
        "coverage": coverage,
        "previous_start": i,
        "previous_end": m,
        "score": best_score,
    }


# ============================================================
# Entry point
# ============================================================

def find_best_overlap(
    previous_text,
    current_text,
    min_words=3,
    max_words=30,
    min_similarity=0.78,
    min_coverage=0.60,
    search_radius=12,
):
    """
    Returns a dict with a `cut` index into current_words, or None.

    Windows: only the last `max_words` of previous and the first
    `max_words + search_radius` of current can participate. The
    overlap is 4 seconds of speech, so anything outside that window
    is a coincidence by construction.
    """
    previous_words = normalize_for_matching(previous_text).split()
    current_words = normalize_for_matching(current_text).split()

    if len(previous_words) < min_words or len(current_words) < min_words:
        return None

    previous_window = previous_words[-max_words:]
    current_window = current_words[: max_words + search_radius]

    exact = find_exact_overlap(
        previous_window, current_window, min_words, max_words
    )
    if exact is not None:
        return exact

    return dp_overlap(
        previous_window,
        current_window,
        min_matches=min_words,
        min_similarity=min_similarity,
        min_coverage=min_coverage,
    )


def format_alignment(alignment, previous_text, current_text, max_words=30):
    """One-line summary plus the aligned text on both sides."""
    previous_words = normalize_for_matching(previous_text).split()
    current_words = normalize_for_matching(current_text).split()

    previous_window = previous_words[-max_words:]

    lines = [
        "    method: {method}  cut: {cut}  matched: {matched}/{aligned_pairs}"
        "  sim: {average_similarity:.3f}  coverage: {coverage:.3f}".format(
            **alignment
        ),
        "    previous tail: "
        + " ".join(
            previous_window[alignment["previous_start"] : alignment["previous_end"]]
        ),
        "    current head:  " + " ".join(current_words[: alignment["cut"]]),
    ]

    return "\n".join(lines)
