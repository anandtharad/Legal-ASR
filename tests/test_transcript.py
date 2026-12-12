"""Step 2.1: pdftotext output -> speaker turns and reference text."""

from sc_asr.stage_2_curate.step_1_transcripts import transcript

PAGE = """1
                    SUPREME COURT OF INDIA
            RECORD OF PROCEEDINGS

  1    CHIEF JUSTICE: Mr. Attorney General, we have your written
  2    submissions. Please proceed.
  3    MR. ATTORNEY GENERAL: My Lords, the question referred to this
  4    Bench is whether the State has competence. [UNCLEAR] In 1950 the
  5    position was different.
  6    JUSTICE B: Which volume are you reading from?
Transcribed by TERES
2
"""


def test_speaker_turns_are_split_on_the_labels():
    turns = transcript.parse_turns(PAGE)
    assert [t.speaker for t in turns] == ["CHIEF JUSTICE", "MR. ATTORNEY GENERAL", "JUSTICE B"]


def test_line_numbers_are_dropped_but_years_in_the_text_are_kept():
    turns = transcript.parse_turns(PAGE)
    body = " ".join(t.text for t in turns)
    assert "In 1950 the position was different" in body
    assert not body.startswith("1 ")
    for n in range(1, 7):                       # no stray line number survived
        assert f" {n} " not in f" {body} ".replace("1950", "")


def test_page_numbers_and_the_footer_are_dropped():
    body = " ".join(t.text for t in transcript.parse_turns(PAGE))
    assert "TERES" not in body
    assert "SUPREME COURT OF INDIA" not in body  # the cover page ends at the first speaker label


def test_markers_are_recorded_and_removed_from_the_text():
    turns = transcript.parse_turns(PAGE)
    ag = next(t for t in turns if t.speaker == "MR. ATTORNEY GENERAL")
    assert ag.markers == ["UNCLEAR"]
    assert "UNCLEAR" not in ag.text


def test_full_text_drops_speaker_labels_and_edge_quotes():
    text = transcript.full_text(transcript.parse_turns(PAGE))
    assert "CHIEF JUSTICE" not in text
    assert transcript.full_text([transcript.Turn("X", "'the matter' is hon'ble")]) == "the matter is hon'ble"


def test_a_long_capitalised_phrase_is_not_mistaken_for_a_speaker_label():
    """MAX_LABEL_WORDS stops a shouted heading from being read as a speaker."""
    text = "A B C D E F G H I J: not a speaker\n  1    CHIEF JUSTICE: a real turn"
    turns = transcript.parse_turns(text)
    assert [t.speaker for t in turns] == ["CHIEF JUSTICE"]


def test_a_transcript_with_no_labels_yields_no_turns_rather_than_garbage():
    assert transcript.parse_turns("just some prose with no speaker labels at all") == []
