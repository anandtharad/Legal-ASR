# Supreme Court ASR: corpus curation and fine-tuning

Builds a fine-tuning corpus from Supreme Court of India oral hearings and uses it
to adapt an English ASR model (NVIDIA Conformer-CTC large) to the court's speech.

The source material is **24 hearings, 82.25 h of audio**, plus 24 PDF transcripts
with **no timestamps**. The pipeline splits the audio into speech spans, transcribes
them with three ASR models, aligns them to the transcripts, builds a corrected
training text for every span, filters and splits the result by case, and trains a
small NeMo adapter on it.

The transcripts are clean, not verbatim. Fillers and repetitions are removed, and interruptions
are tidied into ordinary turns. When one speaker cuts in on another for a second or so, the
transcript usually finishes the first speaker's sentence and only then gives the interruption as
its own turn, so its word order is not always the order in which things were said. That rules out
forced alignment, which assumes the text matches the audio word for word and in order. Instead the
pipeline matches runs of words and keeps only the spans whose text agrees with their stretch of
transcript.

The full write-up is the [report on Notion](https://app.notion.com/p/42bc30ca419281f39d30dd9897e0d613).

| output | where |
|---|---|
| curated dataset | [AnandTharad/Legal-ASR](https://huggingface.co/datasets/AnandTharad/Legal-ASR) on Hugging Face |
| final model (adapter, 24.95 h) | [AnandTharad/legal-conformer-ctc-en-wide](https://huggingface.co/AnandTharad/legal-conformer-ctc-en-wide) |
| earlier version (adapter and full fine-tune on a cleaner 12.17 h subset) | [AnandTharad/legal-conformer-ctc-en-clean](https://huggingface.co/AnandTharad/legal-conformer-ctc-en-clean) |
| per-run measurements (re-scorable) | [`results/`](results/) |

## Pipeline

Four stages, each with a `run.sh` that runs it end to end and a README. Every
step is also a script with `--help` that can run on its own, and every step skips
work already done, so a stage can be re-run after a failure.

| stage | what it does | output (under the data folder) |
|---|---|---|
| [1. fetch](sc_asr/stage_1_fetch/) | read the hearing CSV, download transcript PDFs and audio | `transcripts/`, `audio_raw/` |
| [2. curate](sc_asr/stage_2_curate/) | parse transcripts; 16 kHz audio; speech spans (Silero VAD); transcribe with Whisper, Hima and BODHAN; align to the transcript; build each span's training text | `reference/`, `audio_16k/`, `spans/`, `hypothesis/`, `aligned/`, `targets/` |
| [3. process](sc_asr/stage_3_process/) | keep spans with NED < 0.15 (test < 0.20), split by case, cut clips | `clips/`, `manifests/` |
| [4. train](sc_asr/stage_4_train/) | NeMo adapter training and checkpoint averaging; test and LibriSpeech WER | `runs/` |

```
sc_asr/
  textnorm.py                    text normalisation shared by every stage
  stage_1_fetch/                 catalog.py, fetch.py
  stage_2_curate/
    step_1_transcripts/          transcript.py
    step_2_audio/                prep.py, segment.py
    step_3_transcribe/           transcribe.py, models.py, compare_models.py, bodhan_longform/, maya_engine.py
    step_4_align/                align.py, anchor.py
    step_5_targets/              curate.py, arbitrate.py, repair.py, verdicts.json
  stage_3_process/               create_and_filter_manifest.py, filters.py, splits.json
  stage_4_train/                 run.sh (NeMo scripts), evaluate.py, compare_runs.py
results/                         model-comparison/ (the 7 candidate models); per training run: results.json, epochs.jsonl, predictions/ (test set: base + a folder per model, a file
                                 per epoch), librispeech/ (base + each model's best and averaged checkpoint)
tests/                           113 tests: textnorm, the NED gate, the anchoring invariants, the target rules, transcript parsing, the case-group split,
                                 and a regression test that re-scores every run in results/ against this README
tools/dry_run.py                 steps 2.1, 2.4, 2.5 and stage 3 on a synthetic hearing: no GPU, no downloads, no court data
kaggle/                          three notebooks for Kaggle's free GPUs (verify on CPU, curate, train) and the session notes
```

`compare_models.py` is the early candidate comparison (Whisper, Hima, BODHAN, Maya,
Granite, Parakeet, Gnani) that chose the three models used in step 2.3 (results below).

## Checking it without data or a GPU

```bash
pip install -e ".[dev]"
python -m pytest -q                 # 113 tests, ~17 s
python tools/dry_run.py             # steps 2.1, 2.4, 2.5 and stage 3 on a synthetic hearing
python -m sc_asr.stage_4_train.compare_runs    # re-score every run in results/
```

`tests/test_published_results.py` re-derives every WER in this README from the per-span outputs in
[`results/`](results/), so a published figure cannot drift without a test failing.
`tools/dry_run.py` builds a fake hearing (transcript, speech spans, three models' hypotheses, a tone
mp3) and runs the real curation and filtering code on it, ffmpeg clip cutting included; only the
three steps that need model weights (segment, transcribe, train) are stubbed.

To run it on Kaggle's free GPUs, see [`kaggle/`](kaggle/).

## Running it

On a Linux server with an NVIDIA GPU, `ffmpeg` and `pdftotext` (poppler-utils):

```bash
pip install -e ".[asr,train]"
export HF_TOKEN=hf_...          # BODHAN (step 2.3) is a gated model on Hugging Face
```

```bash
bash sc_asr/stage_1_fetch/run.sh hearings.csv ~/sc_asr_data
bash sc_asr/stage_2_curate/run.sh ~/sc_asr_data
bash sc_asr/stage_3_process/run.sh ~/sc_asr_data
bash sc_asr/stage_4_train/run.sh ~/sc_asr_data
```

The hearing CSV is the assignment material (not in git). The data folder needs
about 16 GB for audio plus clips.

To train without re-running curation, use the published dataset
([AnandTharad/Legal-ASR](https://huggingface.co/datasets/AnandTharad/Legal-ASR)): run stage 1
(for the audio), then `bash sc_asr/stage_3_process/run.sh ~/sc_asr_data --published`,
then stage 4. It holds `data/org/all.jsonl` (all 36 876 spans before filtering) and
`data/proc/{train,dev,test}.jsonl` (what stage 3 keeps from it: 18 695 / 3 330 / 2 183 spans).

## Choosing the transcription models

Before transcribing the corpus, seven candidate models transcribed the same 265 spans (26 minutes of
speech, 12 minutes from each of 3 hearings) with `compare_models.py`. Each was scored against the
span's transcript window; the 218 spans that have a window give the meaningful comparison (the
others have no usable window, which pushes every model to about 0.77). Outputs and scores:
[`results/model-comparison/`](results/model-comparison/).

| model | WER vs transcript | speed in the comparison (× real time, T4) | decision |
|---|---|---|---|
| Gnani (paid API) | 0.247 | 9.1 | reference only: paid, and would send the corpus to a vendor |
| Granite | 0.249 | 2.6 | dropped: no better than Whisper, and about 31 GPU-hours on its own for 82 h |
| **Whisper** | **0.252** | 14.7 | **kept**: as accurate as the best, independent model family; its text places spans in the transcript |
| **BODHAN** | **0.272** | 18.2 | **kept**: Indian-English model that writes numbers as spoken; each span's training text is built from it |
| **Hima** | **0.281** | 24.9 | **kept**: fastest, a third independent opinion for correcting the text |
| Parakeet | 0.408 | 17.0 | dropped: weakest English |
| Maya | 0.410 | 9.3 | dropped: 10.6% of its words come back in Devanagari on English audio |

Transcribing the corpus with the three kept models took about 10 GPU-hours (see Compute and cost). All seven models
remain in `models.py` so the comparison can be re-run; only the three kept ones are used in step 2.3.

## Compute and cost

Everything ran on Kaggle's free GPU sessions (NVIDIA T4, 16 GB); no paid service touched the corpus.

| step | compute |
|---|---|
| transcribing 82 h with Whisper, Hima and BODHAN | measured on a 12-hearing slice (23.3 h of audio): 2.8 GPU-hours on two T4s (Whisper 79 min, BODHAN 58, Hima 31; 18-45× real time); about 10 GPU-hours for all 82 h, roughly 5 h on two cards |
| segmenting, aligning, building targets, filtering | CPU, minutes |
| final adapter, 24.95 h, 10 epochs | 5.6 h on one T4 (about 26 minutes per epoch) |
| comparison runs (12.17 h: adapter; full fine-tune and PEFT LoRA) | 1.7 h and 3.6 h |
| evaluation | GPU or CPU; on 4 CPU cores one model takes about 3 minutes for 1 000 LibriSpeech utterances |

Rented instead, at current T4 prices (marketplaces about $0.11-0.16 per GPU-hour, AWS spot about
$0.21, on-demand about $0.55): reproducing the delivered pipeline (about 16 GPU-hours: transcription
and the final model) costs about $2-9, and every experiment in this project together (about 75
GPU-hours) about $8-41.

Cost shaped the choices:

- **Only self-hosted models label the data.** Gnani (a paid API) was used once, on a 26-minute
  slice, to rank the candidates; running it over 82 h would have used a third of the free quota per
  pass and sent the whole corpus to a vendor.
- **Granite was dropped for cost**: the most accurate of seven candidates, but at 2.6× real time it
  alone would have cost about 31 GPU-hours, three times the other three models together.
- **The final model trains an adapter**: 1.2 M of 122.7 M weights (0.98%), so it fits a free T4 at
  batch size 2 and one 10-epoch run fits a Kaggle session; it also beat full fine-tuning.

## Manual annotation

No audio was transcribed by hand. Each span's training text is built automatically from the three
models' outputs and the court's own published transcript, and spans are kept or dropped by how well
the two agree (NED), not by human review. The only hand-made inputs are small and reusable:

| input | size | what it is |
|---|---|---|
| `step_5_targets/verdicts.json` | 19 entries | reviewed decisions for recurring word pairs where BODHAN and the transcript differ but both are plausible (optional; `review_words.py` lists the candidates) |
| `repair.py` phrase list and mangling table | 34 phrases, 10 manglings | courtroom forms of address and Latin terms, and the known misspellings of "my lord"; every phrase appears in the transcripts |
| `stage_3_process/splits.json` | 5 case groups | which cases are dev and test |

## The dataset

Spans are scored by **NED**, the normalised edit distance between the
arbitrated target and the court transcript.

| set | NED | spans | hours | of which NED < 0.02 |
|---|---|---|---|---|
| train, clean | < 0.02 | 11 598 | 12.17 | 100% |
| train, full | < 0.15 | 18 584 | 24.95 | 12.17 h (48.8%) |
| train, 17.66 h sample | < 0.15 | 13 199 | 17.66 | 8.67 h (49.1%) |
| dev, clean | < 0.02 | 525 | 0.59 | 100% |
| dev, full | < 0.15 | 900 | 1.30 | 0.59 h |
| test | < 0.20 | 2 176 | 3.14 | 1.27 h (1 209 spans) |

The 17.66 h set is a fixed, seeded (1234) sample of 71.03% of the full
train set, drawn separately within each of the 16 training hearings, so it
keeps the full set's mix of clean and harder spans.

`clean` (NED < 0.02) marks the spans the "test clean" WER is scored on. The `ned_max` field in `results/*/results.json` is a
default the training kernel ignores when it is given a span list -- the
span counts in its `subset` field say which set a run trained on.

The split is by **case group**, not by hearing. 16 of the 24 hearings belong
to a case heard over several days, and those days share the bench, the
advocates, the party names and the statutes cited. A split by hearing would
put the same case in train and test and measure memorisation. Test therefore
holds 3 case groups that never appear in training.

## Results

**Final model: `nvidia/stt_en_conformer_ctc_large` with a NeMo bottleneck
adapter, trained with SpecAugment and dropout on all 24.95 h (NED < 0.15) for
10 epochs.** It trains 0.98% of the weights. The sections below show how the
experiments led there.

All in-domain numbers are WER on the same 2 176 test spans (NED < 0.20) from
3 case groups never seen in training, re-scored through one normaliser.
**Clean** is the NED < 0.02 part of them (1 209 spans); **wide** is all 2 176.
**LibriSpeech** is test-clean WER as a multiple of the untouched model's
(2.22% on the 1 000-utterance set), so 1.00× means nothing was forgotten. The
checkpoint reported for each run is the one with the lowest **dev** WER; test
plays no part in choosing it.

| method | what is trained |
|---|---|
| full fine-tune | every weight (100%), lr 3e-4 |
| PEFT LoRA | rank-32 updates on every attention and feed-forward projection (7.03%), lr 1e-3 |
| NeMo adapter | a 64-wide residual bottleneck after each encoder layer (0.98%), lr 1e-3 |

### The final model

All 24.95 h (18 584 spans, 16 hearings), 10 epochs, adapter with
augmentation ([`results/wide-adapter`](results/wide-adapter/)).

| checkpoint | test clean | test wide | LibriSpeech |
|---|---|---|---|
| base model | 0.09565 | 0.14175 | 1.00× |
| chosen by dev (epoch 3) | 0.04130 | 0.08330 | 1.40× |
| **average of best 3** (epochs 3, 5, 4 by dev) | **0.03931** | **0.08078** | **1.40×** |

The averaged model cuts test WER by 59% on clean spans and 43% on all spans,
while LibriSpeech WER rises from 2.22% to 3.10%. Against the same recipe on the
17.66 h sample (round 2 with augmentation, below), the extra data improved the
chosen checkpoint (clean 0.04417 → 0.04130) and reduced forgetting
(1.53× → 1.40×). Dev WER was lowest at epoch 3 (0.0814) and rose slowly after
epoch 5; test WER per epoch is in the run's `results.json`.

### What the final model learned: qualitative observations

Base model against the final model on the 2 176 test spans, aligned word by word after the
same normalisation as the WER (from `results/wide-adapter/predictions/base.jsonl` and `adapter/averaged_best3.jsonl`,
scored against the repaired references with `compare_runs.py --targets`).

| | base | final | change |
|---|---|---|---|
| spans better / worse / same | | 1 025 / 170 / 981 | 713 of the 981 were already perfect |
| substitutions | 2 731 | 1 685 | −38% |
| deletions | 1 259 | 679 | −46% |
| insertions | 737 | 330 | −55% |
| WER, spans < 2 s | 0.168 | 0.057 | −66% |
| WER, spans ≥ 10 s | 0.138 | 0.093 | −32% |

Every test hearing improves by 36-45%. The gain is largest on short spans, which are mostly
forms of address and one-line replies, and smallest on long arguments.

**What it fixed**

- **Courtroom forms of address.** The base model mostly missed or garbled them. Occurrences in
  the output against the reference:

  | phrase | reference | base | final |
  |---|---|---|---|
  | my lord | 162 | 24 | 88 |
  | your lordship | 50 | 19 | 51 |
  | your lordships | 71 | 39 | 82 |

- **Citation and legal vocabulary.** Law-report citations and section numbers now come out
  word for word, with no fillers or letter-by-letter spelling; "etcetera" replaced "etc", and words like para, bench, page, act
  and high court were among the most often fixed.

  | reference | base | final |
  |---|---|---|
  | two thousand and one volume five scc five one nine | two thousand and uh one volume five s c c five one nine | *(exact)* |
  | scc ebc copy if you have the red book with you | uh s c c uh a b c copy if you have the red book with you | *(exact)* |
  | the name of the case is commercial tax officer rajasthan | uh uh the the name of the uh case is commercial tax officer rajas tan | *(exact)* |
  | rule section two twenty one and ten has come up for very internal intensified discussion | rule section two twenty one and tens comeof for internal intensifi discussion | *(exact)* |

  Texts as stored: numbers are written as spoken, by the reference and by both models. For
  WER, numbers are converted to digits on both sides first, so "two thousand and one" and
  "two thousand one" count as the same.

- **Fillers and false starts.** The base model writes "uh" and repeated words that the court's
  transcript leaves out; the final model follows the transcript's clean-verbatim style and
  drops them, which is part of the fall in insertions.
- **Indian names and places**, in part: "assamsan kelagu san gramper is shed" became
  "assam san kalagu sangram pariesha" (reference: assam sankhya lago sangram parishad).

**Where the remaining errors come from**

82% of the final model's 2 694 test errors are in spans that are not clean, where the reference
itself is least certain (WER 0.106 there, against 0.039 on clean spans). Aligning every test span
word by word and sorting the errors by cause:

| cause | errors | share of WER |
|---|---|---|
| short function words dropped or swapped (a, the, it, i) | 632 | 1.9 points |
| near-misses on names and rare words ("assam" → "asam", "sam"; "izhar" → "ishar") | 454 | 1.4 points |
| "my lord" run together into one word ("mylod", "malot") | 161 | 0.5 points |
| singular / plural ("lordship" / "lordships") | 55 | 0.2 points |
| reference wrong, model right | 22+ | 0.1 points |

- **The reference is sometimes the one that is wrong.** The training text is machine-made, so it
  inherits mistakes the repair step could not catch. Where speech is fast, BODHAN hears "my lord"
  as real English words ("my lots", "your lawsuits", "malawi", "mullah", "read to a lot"). The
  repair step never replaces a real word, so these stay in the reference. The final model writes
  "my lords" and "your lordships" correctly and is still counted wrong at least 22 times.
- **"My lord" run together** is the largest error the model makes itself. Counsel say it fast and
  without the "r", so it comes out as one word: "mylod", "malod", "malot". On the 26-minute
  comparison set BODHAN writes it this way in 9 of its 22 uses, and some of these spellings
  survived into the training text. Mapping them back to "my lord" would remove 45 errors
  (WER 0.0808 → 0.0794). Step 2.5 now repairs the known spellings in the targets
  ([`repair.py`](sc_asr/stage_2_curate/step_5_targets/repair.py)).
- **Contractions are written both ways.** BODHAN always expands ("i will"); the court transcript
  contracts ("i'll"). The training text moves between the two depending on which source wins, so
  the same spoken "I'll" appears as "i will" 256 times and "i'll" 105 times in train. The model
  learned both and sometimes mixes them into forms that are neither: "i' will", "can' t",
  "there' is", once "i' willll". The scorer expands every contraction before comparing, so this
  costs only 4 errors, but it makes the text worse to read. Writing every contraction one way in
  the training text would remove the ambiguity.
- **Names it never heard.** The test cases are held out, so their parties and places ("assam",
  "izhar", "diwan") are new; the model gets close without getting them exactly.
- **Sound-alike legal terms** ("stay" heard as "state", "accord" as "court") and spelling
  conventions ("defence" → "defense") make up most of the rest.
- **A text-cleaning bug:** "communiqué" loses its "é" in the training text ("communiqu"),
  costing 5 errors.

### Where general English degrades: LibriSpeech

Every model was run on the same 1 000 LibriSpeech test-clean utterances (the per-utterance outputs
are in each run's `librispeech/` folder) and compared word by word with the base model:

| model | LibriSpeech WER | × base | utterances worse / better | × base, < 4 s | × base, 4-10 s | deletions | empty outputs | new errors that are style |
|---|---|---|---|---|---|---|---|---|
| base | 0.0222 | 1.00 | | | | 33 | 0 | |
| final adapter, averaged (`wide-adapter`) | 0.0310 | 1.40 | 126 / 35 | 1.54 | 1.34 | 47 | 0 | 13% |
| clean-subset adapter, best (`clean-adapter`) | 0.0301 | 1.36 | 121 / 39 | 1.38 | 1.35 | 56 | 0 | 16% |
| full fine-tune, best (`clean-full-and-peft-lora`) | 0.0550 | 2.48 | 344 / 32 | 2.44 | 2.50 | 77 | 0 | 8% |
| PEFT LoRA, best (`clean-full-and-peft-lora`) | 0.1464 | 6.60 | 528 / 23 | 5.35 | 7.07 | 946 | 24 | 3% |

- **The adapters lose little, and mostly on short utterances.** About 1 in 8 utterances gets worse
  (126 of 1 000 for the final model), and 839 are unchanged. Utterances under 4 s degrade most
  (1.54× for the final model, against 1.34× for 4-10 s).
- **Part of it is the court's writing style, not mishearing.** The model learnt the transcripts'
  conventions: "mister" → "mr", "missus" → "mrs", "miss" → "ms", "night" → "tonight", British
  spellings ("color" → "colour", "favorite" → "favourite"), numbers as digits ("too" → "2"),
  contractions written out ("fellow's" → "fellow has"). This is 13% of the final model's new
  errors (16% for the clean-subset adapter); without it the final model is 1.29× the base.
- **The rest are ordinary errors on unfamiliar English:** short function words swapped ("this" →
  "the", "and" → "in"), and rare literary names garbled ("montfichet" → "montfiche",
  "chingachgook" → "chingachkok", "beelzebub" → "beel zibub").
- **Full fine-tuning forgets broadly.** It gets 344 utterances worse (against 126), at every length
  (2.4-2.5×), and style explains under 10% of it: retraining every weight on 12 h of court speech
  moves the whole model, not just its spelling.
- **PEFT LoRA collapses.** Deletions jump from 33 to 946 and 24 utterances come back empty: the
  model stops transcribing part-way ("beth was a beautiful girl the handsomest of the three cousins
  …" → "th the three cousins"). This is why it was dropped after round 1.

### Round 1. Which method? 12.17 h, NED < 0.02, 4 epochs

Three methods on identical data (11 598 spans).

| method | best epoch (by dev) | test clean | test wide | LibriSpeech |
|---|---|---|---|---|
| base model | — | 0.09565 | 0.14175 | 1.00× |
| **NeMo adapter** | 1 | **0.04926** | **0.09914** | **1.36×** |
| full fine-tune | 4 | 0.05618 | 0.10732 | 2.48× |
| PEFT LoRA | 4 | 0.05841 | 0.11581 | 6.60× |

The adapter was best in-domain and forgot least. PEFT LoRA lost to full
fine-tuning on both, so it was dropped.

### Round 2. More, noisier data: 17.66 h, NED < 0.15, 10 epochs

A fixed, seeded 71.03% sample of the NED < 0.15 set, drawn within each
hearing (13 199 spans, 49.1% of hours NED < 0.02). Every run below trained on
byte-identical data, with test, dev and LibriSpeech after every epoch.

In rounds 1 and 2 the adapter trained without SpecAugment, which is the starting point
[NVIDIA's adapter tutorial](https://github.com/nvidia-riva/tutorials/blob/main/asr-finetune-conformer-ctc-adapter-nemo.ipynb) recommends: "first disabling spec augmentation and trying to see if results are good
enough, then adding it back slowly, as needed". Full fine-tuning used SpecAugment.

The adapter's first epoch (0.04655 clean, 1.22×) beat all ten epochs of full
fine-tuning (best 0.05443, 3.57×), but it was best after that first epoch,
while full fine-tuning kept improving.

### Tuning the adapter: learning rate, then SpecAugment

- **Learning rate did not change it.** Repeating the run at 3e-4 and 1e-4 did not
  move the peak: all three rates were best at epoch 1 and worse at every later
  epoch.

  | lr | best epoch | test clean | LibriSpeech | epoch 10 |
  |---|---|---|---|---|
  | 1e-3 | 1 | 0.04655 | 1.22× | 0.07027, 2.70× |
  | 3e-4 | 1 | 0.04862 | 1.30× | 0.06820, 2.11× |
  | 1e-4 | 1 | 0.05125 | 1.20× | 0.07313, 1.88× |

- **BatchNorm drift: not a factor.** NeMo freezes the encoder's 18 BatchNorm
  layers and they stay in eval mode for the whole run.
- **Next step from the tutorial: add SpecAugment back** (with dropout), as below.

### Adding SpecAugment back: adapter, 17.66 h, 10 epochs

Identical to the lr 1e-3 run above except for augmentation.

| epoch | adapter + augmentation | adapter, no augmentation | full fine-tune |
|---|---|---|---|
| 1 | 0.04640 / 0.0897 / 1.28× | 0.04655 / 0.0898 / 1.22× | 0.07727 / 0.1205 / 2.58× |
| 2 | 0.04385 / 0.0908 / 1.34× | 0.05968 / 0.1052 / 2.16× | 0.07409 / 0.1154 / 3.53× |
| 3 | 0.04544 / 0.0911 / 1.50× | 0.06526 / 0.1054 / 2.34× | 0.06557 / 0.1079 / 3.55× |
| 4 | 0.04313 / 0.0893 / 1.49× | 0.06446 / 0.1071 / 2.35× | 0.06430 / 0.1059 / 3.49× |
| 5 | 0.04385 / 0.0883 / 1.60× | 0.06048 / 0.1049 / 2.43× | 0.06207 / 0.1039 / 3.62× |
| 6 | **0.04417 / 0.0855 / 1.53×** | 0.06271 / 0.1030 / 2.39× | 0.05945 / 0.1016 / 3.67× |
| 7 | 0.04441 / 0.0858 / 1.60× | 0.06653 / 0.1055 / 2.52× | 0.05905 / 0.0977 / 3.66× |
| 8 | 0.04504 / 0.0870 / 1.64× | 0.06923 / 0.1059 / 2.65× | 0.05435 / 0.0969 / 3.57× |
| 9 | 0.04520 / 0.0866 / 1.64× | 0.06979 / 0.1088 / 2.67× | **0.05443 / 0.0948 / 3.57×** |
| 10 | 0.04544 / 0.0862 / 1.64× | 0.07027 / 0.1094 / 2.70× | 0.05348 / 0.0952 / 3.56× |

Each cell is test clean / dev / LibriSpeech; bold marks the checkpoint dev
chose (the unaugmented adapter's is epoch 1).

| method, checkpoint chosen by dev | test clean | test wide | LibriSpeech |
|---|---|---|---|
| **adapter + augmentation** (epoch 6) | **0.04417** | **0.08567** | 1.53× |
| adapter, no augmentation (epoch 1) | 0.04655 | 0.09359 | 1.22× |
| full fine-tune (epoch 9) | 0.05443 | 0.09749 | 3.57× |

With SpecAugment the adapter keeps improving past epoch 1: dev improves
to epoch 6 and holds, and the chosen checkpoint is 19% better than full
fine-tuning in-domain with less than half its forgetting. A 3-epoch version of
the same run, whose learning rate decays faster, reached 0.04162 clean at
1.26× (average of its best 3).

### Why the final model is adapter-only

Full fine-tuning was compared with the adapter twice, on identical data each time.
Best checkpoint by dev WER; test WER on clean / all spans, and LibriSpeech as a
multiple of the base model.

| train data | full fine-tune | adapter (dim 64) | adapter better by (clean / all) |
|---|---|---|---|
| 12.17 h, 4 epochs | 0.05618 / 0.10732 · 2.48× | 0.04926 / 0.09914 · 1.36× (no augmentation) | 12% / 8% |
| 17.66 h, 10 epochs | 0.05443 / 0.09749 · 3.57× | 0.04417 / 0.08567 · 1.53× | 19% / 12% |

- **The adapter won both times**, in-domain and by a wide margin on forgetting
  (1.4-1.5× against 2.5-3.6× on LibriSpeech), while training under 1% of the weights.
- **So the final 24.95 h model trains only the adapter.** Full fine-tuning was not
  repeated at 24.95 h: it lost on accuracy at both sizes and forgot 2-3 times more
  general English, which matters for a model meant to transcribe English speech in general.
- **Full fine-tuning kept improving for longer.** At 17.66 h it was still improving at
  epoch 9, while the adapter's dev WER stopped improving at epoch 6. With much more data
  (hundreds of hours from many cases) full fine-tuning or a larger adapter
  (dim 128-256) could overtake it, as is typical for parameter-efficient methods;
  this corpus (82 h of audio, about 15 cases) cannot show where.

Caveats on this comparison:

- **Augmentation differs.** At 12.17 h the adapter trained without SpecAugment
  (the tutorial's starting point) while full fine-tuning used it.
- **A larger adapter was never run.** Every adapter here is dim 64. The PEFT
  LoRA run (7% of the weights) scored worse, but it also ran without
  augmentation and forgot 6.6×, so it says nothing clean about capacity.
- **One run per setting.** Differences of a few percent are within what a
  different seed could produce.

The runs that would settle how far this holds, on the same 24.95 h with 10 epochs and
the same evaluation: a full fine-tune, and the adapter at dim 256
(`model.adapter.linear.dim=256` in `sc_asr/stage_4_train/run.sh`).

### The runs behind the published models

Each folder in `results/` holds a run's per-span test outputs in `predictions/`: `base.jsonl` for the base
model, and a folder per fine-tuned model (`adapter/`, `full_finetune/`, `peft_lora/`) with one file per checkpoint
(`epoch_01.jsonl` …, `best.jsonl`, `averaged_best3.jsonl`), the per-epoch log
(`epochs.jsonl`) and settings (`results.json`). `python -m sc_asr.stage_4_train.compare_runs` re-scores
them from the per-span outputs and prints this table (plus every epoch):

| run (`results/…`) | trained on | checkpoint | test all | test clean | LibriSpeech | published as |
|---|---|---|---|---|---|---|
| `wide-adapter` | 24.95 h, wider set | adapter, best | 0.08330 | 0.04130 | 1.40x | [legal-conformer-ctc-en-wide](https://huggingface.co/AnandTharad/legal-conformer-ctc-en-wide) (`best_single.nemo`) |
| `wide-adapter` | 24.95 h, wider set | adapter, averaged (best 3) | 0.08078 | 0.03931 | 1.40x | [legal-conformer-ctc-en-wide](https://huggingface.co/AnandTharad/legal-conformer-ctc-en-wide) |
| `clean-adapter` | 12.17 h, cleaner subset | adapter, best | 0.09914 | 0.04926 | 1.36x | [legal-conformer-ctc-en-clean](https://huggingface.co/AnandTharad/legal-conformer-ctc-en-clean) |
| `clean-adapter` | 12.17 h, cleaner subset | adapter, averaged (best 3) | 0.08993 | 0.04528 | 1.62x |  |
| `clean-full-and-peft-lora` | 12.17 h, cleaner subset | full fine-tune, best | 0.10732 | 0.05618 | 2.48x | [legal-conformer-ctc-en-clean](https://huggingface.co/AnandTharad/legal-conformer-ctc-en-clean) (full fine-tune) |
| `clean-full-and-peft-lora` | 12.17 h, cleaner subset | full fine-tune, averaged (best 3) | 0.10492 | 0.05396 | 2.41x |  |
| `clean-full-and-peft-lora` | 12.17 h, cleaner subset | peft-lora, best | 0.11581 | 0.05841 | 6.60x |  |
| `clean-full-and-peft-lora` | 12.17 h, cleaner subset | peft-lora, averaged (best 3) | 0.11242 | 0.05945 | 7.34x |  |
| | | base model (all runs) | 0.14175 | 0.09565 | 1.00x | |

LibriSpeech: every model on the same 1 000 test-clean utterances; each run's `librispeech/` folder holds the
per-utterance outputs for the base model and each checkpoint (`<model>/best.jsonl`, `<model>/averaged_best3.jsonl`).

### Summary

A NeMo adapter training under 1% of the weights beats full fine-tuning and
PEFT LoRA on unseen court cases and forgets far less general English. Without
SpecAugment, the recommended starting point, it was best after one epoch and
still won rounds 1 and 2 against full fine-tuning that used SpecAugment; with
SpecAugment added back it keeps improving for six epochs. Trained this way on all 24.95 h and averaged over its
3 best checkpoints, it reaches 0.03931 clean and 0.08078 wide test WER, against
0.09565 and 0.14175 for the base model.

## Caveats

- **Compute and time limits.** Everything ran in free 12-hour GPU sessions, so not every
  comparison could be run under identical settings: some differ in epochs, training-set size or
  augmentation (noted where they occur), and each setting was run once.
- **The test set is 3 case groups** (4 hearings), one of them 73% of the test
  hours. Dev adds 2 more case groups and gives the same ranking. There are no
  confidence intervals; cross-validation over case groups would give them.
- **One run per configuration.** No repeated seeds.
- **Round 1's adapter and PEFT LoRA ran without SpecAugment,** full fine-tuning
  with it, so the comparison favoured full fine-tuning.
- **LibriSpeech is a subset.** To keep each evaluation cheap, every model is scored on the same
  1 000 of test-clean's 2 620 utterances; test-other was not measured.
- **Checkpoints are chosen on dev,** so the reported test figure is not always
  the lowest one.
- **Rounds 1 and 2 differ in data size and label noise at once.**
- **Round 2 used a 17.66 h sample** of the training set, sized to fit a 10-epoch run
  into Kaggle's 12-hour session; it is identical for every run in that round. The
  final model trained on all 24.95 h.
- The runs in `results/` (table above) were trained on Kaggle with an earlier version of
  this code; each `results.json` records the run's settings and the hours it trained on.

## Future improvements

- **Retrain on the repaired targets.** The published model was trained before step 2.5's repair was
  wired in; its largest remaining error (writing "my lord" as one word) comes from that text.
- **Cleaner training text.** Write every contraction one way, map run-together forms of "my lord"
  back to two words, catch "my lord" misheard as real words ("lawsuits", "malawi") by checking
  against the transcript, and keep accented letters ("communiqué").
- **A small hand-checked test set** (1-2 hours) to turn agreement with machine-made targets into a
  true WER.
- **Ablation over trainable parameters.** Train the adapter at increasing sizes (dim 32, 64, 128,
  256, and LoRA ranks) and full fine-tuning on the same 24.95 h, under identical settings, to measure
  how in-domain gains and forgetting of general English (LibriSpeech) change as the number of
  trainable parameters grows, and where the best trade-off lies.
- **Keep more general English.** Mix some general English speech into training (replay), or
  normalise the court's writing conventions ("mr", British spellings, digits) out of the targets, to
  reduce the LibriSpeech drift.
- **Names and rare terms.** Case-specific vocabulary (party, counsel and place names from the cause
  list or earlier transcripts) as contextual biasing or a small language model at decoding.
- **Pseudolabelling with the fine-tuned model.** 12 057 spans (13.1 h of speech) are dropped today
  because the three general models' text disagrees too much with the transcript. The fine-tuned
  model, now familiar with courtroom speech, can transcribe them again as a fourth, in-domain
  opinion; spans where its text agrees with the transcript can rejoin the training set, and
  retraining on the larger set closes the loop. Better placement of spans in transcript gaps and
  checks for spans cut inside a word would recover more.
- **Stronger evaluation.** Cross-validation over case groups for confidence intervals; long
  utterances and LibriSpeech test-other.
- **Run the whole pipeline on one GPU server** with the current code (transcription and training
  were last run with the earlier Kaggle version).
