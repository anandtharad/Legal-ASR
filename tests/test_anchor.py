"""
anchor.py places every span in the court transcript without timestamps. It is the riskiest code in
the repo: a silent off-by-one here mispairs audio and text for a whole hearing, and nothing
downstream would notice. These tests assert the invariants that make that impossible.
"""

from sc_asr.stage_2_curate.step_3_transcribe.transcribe import Hypothesis
from sc_asr.stage_2_curate.step_4_align import anchor

REFERENCE = (
    "my lords the question referred to this bench is whether the state has legislative competence "
    "over industrial alcohol under entry thirty three of list three your lordships will recall that "
    "synthetics and chemicals was decided by a seven judge bench i am deeply obliged the impugned "
    "notification was issued under section two of the act read with section eighteen and the high "
    "court held that the field was unoccupied"
)


def spans_from(texts, words_per_second=2.6):
    """One Hypothesis per span, in time order, with a duration that fits its words."""
    out, t = [], 0.0
    for i, text in enumerate(texts):
        dur = max(1.0, len(text.split()) / words_per_second)
        out.append(Hypothesis(f"h_{i:03d}", "h", round(t, 3), round(t + dur, 3), round(dur, 3),
                              "whisper", text))
        t += dur + 0.3
    return out


def chunks(reference, size=7):
    words = reference.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def test_windows_run_forward_and_never_overlap():
    report = anchor.anchor_spans(spans_from(chunks(REFERENCE)), REFERENCE)
    assert report.check() == []


def test_every_span_gets_its_own_stretch_of_the_transcript():
    texts = chunks(REFERENCE)
    report = anchor.anchor_spans(spans_from(texts), REFERENCE)
    assert len(report.anchors) == len(texts)
    for window, text in zip(report.anchors, texts):
        # the span's own words must be inside the window it was given
        assert text.split()[0] in window.ref_text.split()


def test_coverage_is_high_when_the_transcript_matches_the_audio():
    report = anchor.anchor_spans(spans_from(chunks(REFERENCE)), REFERENCE)
    assert report.coverage > 0.9


def test_coverage_collapses_when_the_transcript_is_of_a_different_hearing():
    """align.py refuses a hearing below MIN_COVERAGE (0.35). This is the signal it refuses on, and
    it is why the published run excludes 92872006_2024-01-30."""
    unrelated = "the appellant seeks condonation of delay in filing the special leave petition " * 6
    report = anchor.anchor_spans(spans_from(chunks(REFERENCE)), unrelated)
    assert report.coverage < 0.35
    assert report.check() == []                     # still structurally valid, just not this audio


def test_a_span_never_gets_more_words_than_it_could_have_been_spoken():
    """At most MAX_WORDS_PER_SECOND (5) transcript words per second of audio, so a short span
    cannot absorb a long stretch of transcript."""
    report = anchor.anchor_spans(spans_from(chunks(REFERENCE)), REFERENCE)
    for window, span in zip(report.anchors, spans_from(chunks(REFERENCE))):
        assert window.end - window.start <= int(span.duration_s * anchor.MAX_WORDS_PER_SECOND) + 1


def test_a_span_whose_words_are_not_in_the_transcript_is_placed_in_the_gap_not_pinned():
    texts = chunks(REFERENCE)
    texts[3] = "uh yes quite so indeed"                 # nothing here is in the transcript
    report = anchor.anchor_spans(spans_from(texts), REFERENCE)
    assert report.check() == []
    assert report.anchors[3].pinned is False
    assert report.anchors[2].pinned and report.anchors[4].pinned


def test_an_empty_transcript_gives_empty_windows_without_crashing():
    report = anchor.anchor_spans(spans_from(chunks(REFERENCE)), "")
    assert report.check() == []
    assert all(w.ref_text == "" for w in report.anchors)


def test_check_catches_a_window_that_runs_backwards():
    """The guard itself must work: build a bad report by hand and confirm check() reports it."""
    bad = anchor.AnchorReport([anchor.Window("a", 10, 20, "", 0, 0, True),
                               anchor.Window("b", 5, 8, "", 0, 0, True)], 0, 0, 0)
    assert bad.check()
