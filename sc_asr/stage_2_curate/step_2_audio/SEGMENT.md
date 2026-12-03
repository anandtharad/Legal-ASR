# How `segment.py` works

`segment.py` turns one hearing's 16 kHz wav (from `prep.py`) into **speech spans**
of 1-20 seconds. Every later step works span by span: each span is transcribed by
the ASR models, matched to the court transcript, and becomes one training utterance.

```bash
python -m sc_asr.stage_2_curate.step_2_audio.segment ~/sc_asr_data
```

Output: `spans/<hearing>.json`, a list of `{span_id, hearing_id, start_s, end_s}`.

## The flow

![segment.py flow](docs/segment_flow.svg)

`segment_file()` does three things for each wav:

1. **Find speech regions** with the Silero VAD (`get_speech_timestamps`). Pauses
   shorter than 300 ms stay inside a region (`MIN_SILENCE_MS`), so a region is a
   stretch of continuous talk; each region is padded by 120 ms (`SPEECH_PAD_MS`)
   so the first and last sounds are not clipped.
2. **Measure this recording's "quiet" level** (`quiet_floor_db()`, below). It is
   needed only to find pauses inside long regions.
3. **Turn regions into spans** (`split_long()`): a region of up to 20 s
   (`HARD_MAX_S`) is kept whole; a longer one is cut at pauses into pieces of
   about 15 s (`MAX_SPAN_S`); any piece under 1 s (`MIN_SPAN_S`) is dropped.

Why these lengths: the ASR models accept 30 s, but long spans are where models
start repeating themselves, and every cut risks splitting a word. 15 s is the aim,
20 s is allowed rather than cutting through speech.

## Splitting a long region

![splitting a long region](docs/segment_split.svg)

`split_long()` works in four steps.

1. **How many pieces.** `ceil(length / 15 s)` pieces is the target; `ceil(length / 20 s)`
   is the fewest allowed. The target is reduced if pieces would be under 1 s.
2. **Where to look.** For equal pieces the cuts would fall at `k x length / pieces`
   (the *ideal* positions). Around each ideal cut the search window is 40% of a
   piece either side (`BOUNDARY_SEARCH_FRACTION`), limited so that every piece
   stays between 1 and 20 s. Cuts are placed left to right, each one after the
   previous.
3. **Candidate pauses** (`find_pauses()`), from two sources:
   - **the VAD again, at three stricter settings** (`SPLIT_VAD_TIERS`). The first
     pass called the whole region one stretch of speech, so re-running it with the
     same settings would find nothing; higher thresholds and shorter minimum
     silences expose the shorter pauses inside it. It stops as soon as there are
     enough pauses of at least 90 ms for every cut;
   - **low-energy stretches**: runs of 5 ms frames whose level is below the
     recording's quiet level, which catches pauses the VAD smooths over.
4. **Pick the best pause** (`best_pause()`) in the window by a score:

   | part of the score | why |
   |---|---|
   | `min(pause ms, 600) / 600` | a longer pause is a safer cut (counts up to 600 ms) |
   | `- 0.8 x distance from ideal / half the window` | stay close to equal pieces |
   | `+ 0.35` if it is a VAD pause | the VAD's pauses are more reliable than quiet patches |
   | `- 1` if the pause is under 90 ms | that short a gap can be inside a word ("a-ppeal") |

   If the window has no pause, the search widens to every position that keeps
   all pieces 1-20 s. If there is still none, the cut is **forced**: it goes at the
   quietest 5 ms frame, choosing among frames within 3 dB of the quietest the one
   nearest the ideal position (`NEAR_MIN_DB`), so pieces stay even.

Finally, **fewer pieces are tried if a cut was forced**: from the target count
down to the fewest allowed, the first arrangement with no forced cut is used (or
the one with the fewest). A 34 s region that offers only one pause becomes
2 x 17 s cut at that pause rather than 3 x 11 s with a cut through a word.

## What counts as quiet

![quiet level](docs/segment_quiet.svg)

`quiet_floor_db()` sets the level below which a frame counts as a pause, **from
this recording's own levels**, so one setting works for a quiet courtroom and a
noisy one:

- every 25 ms frame gets an RMS level;
- **speech level** = 95th percentile of the frames inside VAD regions;
- **noise floor** = 5th percentile of the frames between regions. Frames before
  the first region and after the last are ignored, because many hearings open
  with minutes of silence or dead air that is not the room's noise;
- **margin** = a quarter of the SNR (speech minus noise), kept between 3 and 10 dB;
- **quiet level** = noise floor + margin, but at least 12 dB below the speech
  level.

If a recording has too few frames between regions, the noise floor comes from the
quietest frames inside the speech area; if the VAD found almost nothing, from the
whole file.

## Settings at a glance

| setting | value | meaning |
|---|---|---|
| `MIN_SILENCE_MS` | 300 | pauses shorter than this stay inside a region |
| `SPEECH_PAD_MS` | 120 | padding added to each region |
| `MAX_SPAN_S` | 15 | target piece length when splitting |
| `HARD_MAX_S` | 20 | regions up to this are kept whole; no piece is longer |
| `MIN_SPAN_S` | 1 | shorter pieces are dropped |
| `SPLIT_VAD_TIERS` | 3 settings | stricter VAD passes used only inside long regions |
| `MIN_BOUNDARY_SILENCE_MS` | 90 | shorter gaps are penalised as possibly inside a word |
| `BOUNDARY_SEARCH_FRACTION` | 0.40 | search window, as a share of a piece, either side of the ideal cut |
| `VAD_SOURCE_BONUS` | 0.35 | preference for VAD pauses over quiet patches |
| `NEAR_MIN_DB` | 3 | for a forced cut, frames this close to the quietest count as equally quiet |
| `RMS_FRAME_MS`, `RMS_HOP_MS` | 25, 5 | frame size and step for finding pauses (5 ms locates a 90 ms pause precisely) |

The numbers in the diagrams are a worked example, not a real hearing; the scores
in the splitting diagram are computed with the code's formula.
