"""
Finds each span's stretch of the court transcript (its window), although the transcript has no times.
Explained step by step, with a worked example, in ANCHOR.md:
  1. match  runs of 3+ words found in both the model's text and the transcript;
  2. pin    each span with matches is pinned to the transcript from its first to its last match;
  3. gaps   transcript words between two pins go to the unpinned spans between them, in time order,
            split by how many words the model heard in each;
  4. tails  each pinned span extends forward to the next window;
  never more than 5 transcript words per second of a span's audio (its limit).
Used by align.py.
"""

from dataclasses import dataclass
from difflib import SequenceMatcher

from ... import textnorm

MIN_RUN = 3                   # a match must be at least 3 words in a row to count
MAX_WORDS_PER_SECOND = 5.0    # a span's limit: at most this many transcript words per second of audio


@dataclass
class Window:
    span_id: str
    start: int            # first transcript word of the window
    end: int              # one past the last
    ref_text: str
    matched: int          # the span's words found in the transcript
    words: int            # the span's words (as the model heard them)
    pinned: bool          # placed by its own words (else by its position in a gap)
    hit_limit: bool = False


@dataclass
class AnchorReport:
    anchors: list         # one Window per span, in time order
    words: int            # model words over all spans
    ref_words: int        # transcript words
    matched_words: int    # model words found in the transcript

    @property
    def coverage(self):
        """Share of the model's words found in the transcript."""
        return self.matched_words / self.words if self.words else 0.0

    def summary(self):
        pinned = sum(w.pinned for w in self.anchors)
        assigned = sum(w.end - w.start for w in self.anchors)
        return (f"{len(self.anchors)} spans: {pinned} pinned by their own words, "
                f"{len(self.anchors) - pinned} placed in gaps | "
                f"{self.matched_words}/{self.words} model words matched ({100 * self.coverage:.1f}%) | "
                f"{assigned}/{self.ref_words} transcript words assigned")

    def check(self):
        """Windows must run forward and never overlap."""
        problems, prev = [], 0
        for w in self.anchors:
            if w.start < prev:
                problems.append(f"{w.span_id}: window starts at {w.start}, before the previous end {prev}")
            if w.end < w.start:
                problems.append(f"{w.span_id}: inverted window [{w.start}, {w.end})")
            prev = max(prev, w.end)
        return problems


def share(total, claims):
    """Split `total` words among (span, weight, limit) claims in proportion to weight, none above its limit."""
    if total <= 0 or not claims:
        return {k: 0 for k, _, _ in claims}
    weight = sum(w for _, w, _ in claims)
    sizes = {k: max(0, min(int(round(total * w / weight if weight else total / len(claims))), limit))
             for k, w, limit in claims}
    extra = sum(sizes.values()) - total               # rounding gave out too many: take them back from the end
    for k, _, _ in reversed(claims):
        if extra <= 0:
            break
        take = min(sizes[k], extra)
        sizes[k] -= take
        extra -= take
    return sizes


def match_words(spans, ref_words):
    """Step 1. Returns span_of (span of each model word), words (per span), ref_of (model word -> transcript word)."""
    model_words, span_of = [], []
    for k, span in enumerate(spans):
        for w in textnorm.loose(span.text).split():
            model_words.append(w)
            span_of.append(k)
    words = [0] * len(spans)
    for k in span_of:
        words[k] += 1
    runs = [r for r in SequenceMatcher(None, model_words, ref_words, autojunk=False).get_matching_blocks()
            if r.size >= MIN_RUN]
    ref_of = {r.a + i: r.b + i for r in runs for i in range(r.size)}
    return span_of, words, ref_of


def find_pins(span_of, words, ref_of, n):
    """Step 2. Each span's pin (first and last matched transcript word), its matched-word count,
    and how many of its words came before its first match. Pins that would go backwards are dropped."""
    pin_start, pin_end, matched, first_match = {}, {}, {}, {}
    for m in sorted(ref_of):
        k, r = span_of[m], ref_of[m]
        if k not in pin_start:
            pin_start[k], first_match[k] = r, m
        pin_end[k] = r
        matched[k] = matched.get(k, 0) + 1

    span_first_word = {}
    for m, k in enumerate(span_of):
        span_first_word.setdefault(k, m)
    unmatched_before = {k: first_match[k] - span_first_word[k] for k in pin_start}

    pinned, last_end = [], -1
    for k in range(n):
        if k not in pin_start:
            continue
        if pin_start[k] <= last_end:                  # goes backwards in the transcript: a coincidence
            del pin_start[k], pin_end[k]
            continue
        pinned.append(k)
        last_end = pin_end[k]
    return pin_start, pin_end, matched, unmatched_before, pinned


def place_windows(n, n_ref, words, limit, pin_start, pin_end, unmatched_before, pinned):
    """Steps 3 and 4. Returns start, end (transcript word range per span) and the spans that hit their limit."""
    start, end, hit_limit = {}, {}, set()

    def lay_out(spans, at, sizes):
        """Give `spans` consecutive windows from transcript word `at`, in time order."""
        for k in spans:
            start[k], end[k] = at, at + sizes[k]
            at += sizes[k]
            if limit(k) and sizes[k] >= limit(k):
                hit_limit.add(k)
        return at

    def claims(spans):
        return [(k, max(1.0, float(words[k])), limit(k)) for k in spans]   # weight = words heard

    if not pinned:                                    # nothing matched: share the whole transcript
        lay_out(range(n), 0, share(n_ref, claims(range(n))))
        return start, end, hit_limit

    # Step 3: the gap before each pin goes to the unpinned spans in it, and to the pinned span's
    # own unmatched words before its pin.
    prev = None
    for p in pinned:
        gap_start = pin_end[prev] + 1 if prev is not None else 0
        gap_end = pin_start[p]
        between = list(range(prev + 1 if prev is not None else 0, p))
        before_limit = max(0, limit(p) - (pin_end[p] - pin_start[p] + 1))
        sizes = share(gap_end - gap_start,
                      claims(between) + [(p, float(unmatched_before.get(p, 0)), before_limit)])
        at = lay_out(between, gap_start, sizes)
        start[p] = max(at, gap_end - sizes[p])        # the pinned span's window starts before its pin
        if before_limit and sizes[p] >= before_limit:
            hit_limit.add(p)
        prev = p

    # Step 4: each pinned span's tail runs forward to the next window, within its limit.
    for idx, p in enumerate(pinned):
        last = idx + 1 == len(pinned)
        after = list(range(p + 1, n if last else pinned[idx + 1]))
        next_start = n_ref if last else (min(start[pinned[idx + 1]], start[after[0]]) if after
                                         else start[pinned[idx + 1]])
        tail_limit = max(0, limit(p) - (pin_end[p] + 1 - start[p]))
        tail = min(max(0, next_start - (pin_end[p] + 1)), tail_limit)
        end[p] = pin_end[p] + 1 + tail
        if tail_limit and tail >= tail_limit:
            hit_limit.add(p)
        if last:                                      # unpinned spans after the last pin share what is left
            lay_out(after, end[p], share(n_ref - end[p], claims(after)))

    for k in range(n):
        start.setdefault(k, 0)
        end.setdefault(k, start[k])
    return start, end, hit_limit


def anchor_spans(spans, ref_text):
    """`spans`: one model's Hypothesis records for a hearing, in time order. Returns an AnchorReport."""
    ref_words = textnorm.loose(ref_text).split()
    n = len(spans)

    def limit(k):
        return max(0, int(float(getattr(spans[k], "duration_s", 0.0) or 0.0) * MAX_WORDS_PER_SECOND))

    span_of, words, ref_of = match_words(spans, ref_words)
    pin_start, pin_end, matched, unmatched_before, pinned = find_pins(span_of, words, ref_of, n)
    start, end, hit_limit = place_windows(n, len(ref_words), words, limit, pin_start, pin_end,
                                          unmatched_before, pinned)
    windows = []
    for k, span in enumerate(spans):
        a, b = start.get(k, 0), max(start.get(k, 0), end.get(k, 0))
        windows.append(Window(span.span_id, a, b, " ".join(ref_words[a:b]), matched.get(k, 0), words[k],
                              k in pin_start, k in hit_limit))
    return AnchorReport(windows, len(span_of), len(ref_words), len(ref_of))
