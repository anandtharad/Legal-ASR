# Stage 2 — Curate

Turns the downloaded transcripts and audio into one training target per speech span.

| step | file | input | output |
|---|---|---|---|
| 1. transcripts | `step_1_transcripts/transcript.py` | `transcripts/*.pdf` | `reference/*.json` (plain reference text) |
| 2a. audio | `step_2_audio/prep.py` | `audio_raw/*.mp3` | `audio_16k/*.wav` (16 kHz mono) |
| 2b. spans | `step_2_audio/segment.py` ([how it works](step_2_audio/SEGMENT.md)) | `audio_16k/*.wav` | `spans/*.json` (1-20 s speech spans) |
| 3. transcribe | `step_3_transcribe/transcribe.py` (models in `models.py`) | spans + wav | `hypothesis/*.<model>.jsonl` (Whisper, Hima, BODHAN; GPU) |
| 4. align | `step_4_align/align.py` ([how spans are placed](step_4_align/ANCHOR.md)) | hypotheses + reference | `aligned/*.jsonl` (each span's stretch of transcript, with edge words no model heard trimmed) |
| 5. targets | `step_5_targets/curate.py` (rules in `arbitrate.py`, `repair.py`) | aligned rows | `targets/*.jsonl` (training text) |

All paths are under the data folder. Run the whole stage:

```bash
export HF_TOKEN=hf_...        # BODHAN is a gated model
bash sc_asr/stage_2_curate/run.sh ~/sc_asr_data
```

or one step at a time:

```bash
python -m sc_asr.stage_2_curate.step_1_transcripts.transcript ~/sc_asr_data
python -m sc_asr.stage_2_curate.step_2_audio.prep ~/sc_asr_data
python -m sc_asr.stage_2_curate.step_2_audio.segment ~/sc_asr_data
python -m sc_asr.stage_2_curate.step_3_transcribe.transcribe ~/sc_asr_data
python -m sc_asr.stage_2_curate.step_4_align.align ~/sc_asr_data
python -m sc_asr.stage_2_curate.step_5_targets.curate ~/sc_asr_data
```

Every step accepts `--help` and skips work already done. Step 1 needs `pdftotext`
(poppler-utils), step 2 needs `ffmpeg`, step 3 needs a GPU.

**Model comparison** (done once, early, to choose the three models above): runs every
candidate (Whisper, Hima, BODHAN, Maya, Granite, Parakeet, and Gnani with an API key)
on a 20-minute window of three hearings and scores them against the transcript:

```bash
python -m sc_asr.stage_2_curate.step_3_transcribe.compare_models ~/sc_asr_data ~/model_comparison hearings.csv
```

**How a target is built** (step 5): BODHAN's text is corrected toward the span's transcript window
word by word (`arbitrate.py`), then `repair.py`
- fixes known manglings of the forms of address ("malad", "milot" → "my lord");
- where the window contains a courtroom phrase (forms of address, Latin terms, names and phrases
  frequent in the transcripts) and the target has a sound-alike non-word instead, uses the phrase
  ("malord" → "my lord", "interalia" → "inter alia", "udhav thakre" → "uddhav thackeray"); real
  English words are never replaced;
- rejoins contractions the models split ("it s" → "it's", "don t" → "don't").

Over the whole corpus this changes 1 915 of 36 876 targets.

**Reviewing undecided words** (optional): where BODHAN and the transcript use different
words that sound alike and are both plausible, BODHAN's word is kept. To see those pairs,
most frequent first, and decide them by hand in `step_5_targets/verdicts.json`:

```bash
python -m sc_asr.stage_2_curate.step_5_targets.review_words ~/sc_asr_data
```
