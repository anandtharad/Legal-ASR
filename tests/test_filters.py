"""The quality gate that decides which spans become training data (stage 3)."""

import pytest

from sc_asr.stage_3_process import filters


def test_ned_is_zero_for_the_same_text_whichever_spelling():
    assert filters.ned("section three seventy", "Section 370") == 0.0


def test_ned_is_one_when_nothing_is_shared_and_none_when_both_are_empty():
    assert filters.ned("", "anything") == 1.0
    assert filters.ned("", "") is None


def test_ned_grows_with_the_difference():
    close = filters.ned("my lords the question referred", "my lords the question refered")
    far = filters.ned("my lords the question referred", "entirely different wording here")
    assert 0 < close < 0.1 < far <= 1.0


@pytest.mark.parametrize("words, expected", [
    (["yes"] * 10, True),                                            # a model loop
    ("my lords the question referred to this bench".split(), False),
    # 6 repeats but only 24% of the words: under the 30% share, so not a loop
    (("no " * 6 + "but then it is made more daunting by your lordships insistence on the paperless series").split(),
     False),
])
def test_is_loop(words, expected):
    assert filters.is_loop(words) is expected


def test_a_short_run_of_genuine_repetition_is_a_loop_a_known_sharp_edge():
    """Counsel really do say "No, no, no. Don't." -- 7 of 18 words is 39%, over the 30% share, so
    a real utterance like this is dropped. Pinned so the trade-off is visible, not accidental."""
    assert filters.is_loop("no no no no no no no dont i am requesting the honourable court my lord".split()) is True


def row(target, reference, duration_s=3.0):
    return {"target": target, "reference": reference, "duration_s": duration_s}


@pytest.mark.parametrize("r, reason", [
    (row("", "my lords"), "empty"),
    (row(" ".join("abcdefghijklmnopqrst"), "my lords", duration_s=1.0), "too fast"),
    (row("yes " * 8, "yes"), "loop"),
    (row("section 370", "section 370"), "digit"),                    # the model's alphabet has no digits
    (row("my lord", ""), "no reference"),
    (row("totally different words here", "my lords the question referred"), "ned too high"),
])
def test_assess_rejects(r, reason):
    keep, got, _ = filters.assess(r, ned_max=0.15)
    assert (keep, got) == (False, reason)


def test_assess_keeps_a_good_span():
    keep, reason, score = filters.assess(row("my lords the question referred", "my lords the question referred"),
                                         ned_max=0.15)
    assert (keep, reason) == (True, "keep")
    assert score == 0.0


def test_the_test_band_is_wider_than_the_train_band():
    """A span 17% away from its transcript is training noise but still usable as a test reference."""
    r = row("my lords the question refered to this bensh", "my lords the question referred to this bench")
    score = filters.ned(r["reference"], r["target"])
    assert 0.02 < score < 0.20
