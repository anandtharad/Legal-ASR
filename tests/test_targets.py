"""
Step 2.5: the training text. arbitrate.py decides, word group by word group, whether to keep
BODHAN's words or the court transcript's; repair.py then fixes courtroom terms. One test per rule,
in the order the docstring of arbitrate.py lists them.
"""

import pytest

from sc_asr.stage_2_curate.step_5_targets import arbitrate, repair

# Word counts from the transcripts, which rule 5 consults to decide whether a word is a real court word.
VOCAB = arbitrate.corpus_vocab([
    "my lords the question referred to this bench your lordships section 370 defence honourable "
    "impugned judgment rectified spirit entry eight list two " * 6
])


def target(spine, window, **kw):
    text, log = arbitrate.build_target(spine, window, vocab=VOCAB,
                                       witnesses=kw.pop("witnesses", {"whisper": spine, "hima": spine}), **kw)
    return text, log


def test_agreement_keeps_the_text_unchanged():
    assert target("my lords the question referred", "my lords the question referred")[0] == \
           "my lords the question referred"


def test_a_sound_alike_misspelling_is_corrected_to_the_transcript():
    text, log = target("my lord the question refered to this bench",
                       "my lord the question referred to this bench")
    assert text == "my lord the question referred to this bench"
    assert log == ["'refered' -> 'referred'"]


def test_the_transcripts_digits_do_not_enter_the_target():
    """Rule 2: the same number written two ways keeps BODHAN's spoken form, so the target stays
    inside the model's alphabet (stage 3 drops any target containing a digit)."""
    text, _ = target("section three seventy of the constitution", "section 370 of the constitution")
    assert text == "section three seventy of the constitution"
    assert not any(c.isdigit() for c in text)


def test_canonical_spelling_is_applied():
    text, log = target("the defense of the accused", "the defence of the accused")
    assert text == "the defence of the accused"
    assert "canonical spelling" in log[0]


def test_bodhan_wins_when_the_two_sound_nothing_alike():
    """Rule 6: the transcript is clean, not verbatim, so text nobody said must not be pulled in."""
    text, _ = target("and that is the whole point", "my lords i am deeply obliged")
    assert text == "and that is the whole point"


def test_words_only_the_transcript_has_are_never_added():
    text, _ = target("the question referred", "my lords the question referred to this bench")
    assert text == "the question referred"


def test_no_window_means_bodhan_is_kept_as_it_is():
    assert target("totally unrelated words", "")[0] == "totally unrelated words"


def test_no_bodhan_text_means_no_target():
    assert target("", "my lords")[0] == ""


def test_fillers_are_stripped_from_the_target():
    text, _ = target("uh my lords uh the question referred", "my lords the question referred")
    assert "uh" not in text.split()


# ---------------------------------------------------------------- repair.py

@pytest.mark.parametrize("mangled, fixed", [
    ("milot", "my lord"),
    ("milords", "my lords"),
    ("lord ship", "lordship"),
    ("scoreships", "lordships"),
])
def test_known_manglings_of_my_lord_are_repaired(mangled, fixed):
    text, edits = repair.repair_text(f"i am obliged {mangled} and i will proceed", "", {})
    assert fixed in text
    assert edits


def test_skeleton_maps_run_together_forms_of_my_lord_together():
    """"mylod" and "malot" are the same consonant skeleton, which is how sound-alike matching finds them."""
    assert repair.skeleton("mylod") == repair.skeleton("malot")
    assert repair.skeleton("lord") != repair.skeleton("state")


@pytest.mark.parametrize("split, joined", [
    ("it s a matter", "it's a matter"),
    ("don t press it", "don't press it"),
    ("i ll come to this", "i'll come to this"),
    ("i m obliged", "i'm obliged"),
    ("the lordship s judgment", "the lordship's judgment"),
])
def test_contractions_split_by_the_models_are_rejoined(split, joined):
    assert repair.join_contractions(split) == joined


def test_a_spelled_out_citation_is_not_mistaken_for_a_contraction():
    """"s c c five one nine" must stay as it is: the 's' is a letter being spelled, not "is"."""
    assert repair.join_contractions("s c c five one nine") == "s c c five one nine"
