"""textnorm is used by every stage and by every WER and NED, so its behaviour is pinned here."""

import pytest

from sc_asr import textnorm as tn


@pytest.mark.parametrize("raw, expected", [
    ("It's two thousand and one, Volume 5 SCC 519.", "it's two thousand and one volume 5 scc 519"),
    ("Your Lordship's judgment", "your lordship's judgment"),
    ("hon'ble court", "hon'ble court"),
    ("  double   spaces\tand\nnewlines ", "double spaces and newlines"),
])
def test_loose_keeps_apostrophes_and_digits(raw, expected):
    assert tn.loose(raw) == expected


def test_loose_drops_non_latin():
    # Maya returned Devanagari on English audio; it must not reach a score or a target.
    assert tn.loose("my lord क्या") == "my lord"


@pytest.mark.parametrize("raw, expected", [
    # Numbers are written as spoken on both sides, so scoring must make the two forms equal.
    ("two thousand and one", "2001"),
    ("2001", "2001"),
    ("three seventy", "370"),
    ("Section 370", "section 370"),
    ("three hundred and five", "305"),
    ("nineteen ninety", "1990"),
    ("five one nine", "519"),
    ("twenty five lakhs", "2500000"),
    ("the 21st of March", "the 21 of march"),
])
def test_scoring_numbers(raw, expected):
    assert tn.scoring(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("it's a matter", "it is a matter"),
    ("I'll not press it", "i will not press it"),
    ("don't", "do not"),
    ("won't", "will not"),
    ("cannot", "cannot"),
    ("let's", "let us"),
    # possessive 's collapses, so "lordship's" and "lordships" score the same
    ("Your Lordship's judgment", "your lordships judgment"),
])
def test_scoring_contractions(raw, expected):
    assert tn.scoring(raw) == expected


def test_scoring_makes_the_two_spellings_of_a_citation_equal():
    assert tn.scoring("two thousand and one volume five scc five one nine") == \
           tn.scoring("2001 Volume 5 SCC 519")


def test_strip_fillers_tidies_the_commas_it_leaves_behind():
    assert tn.strip_fillers("Well, uh, um I think, uh, so.") == "Well, I think, so."


def test_strip_fillers_keeps_real_words():
    assert tn.strip_fillers("a humble submission") == "a humble submission"


@pytest.mark.parametrize("a, b, expected", [
    ("kitten", "sitting", 3),
    ("", "abc", 3),
    ("same", "same", 0),
    (["a", "b", "c"], ["a", "x", "c"], 1),          # also works on word lists, which is how WER uses it
])
def test_edit_distance(a, b, expected):
    assert tn.edit_distance(a, b) == expected


def test_accented_letters_are_lost_a_known_limitation():
    """Documented in the README: "communique" loses its accent in the targets and costs ~5 test errors.
    Pinned so that fixing it is a deliberate change, not a surprise."""
    assert tn.loose("communiqué") == "communiqu"
