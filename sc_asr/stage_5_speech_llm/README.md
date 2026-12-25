# Stage 5 — Speech LLM: which layer should the audio enter?

Stages 1-4 adapt an ASR model. This stage tests a different kind: a frozen text LLM (Qwen3.5-4B) that is handed
audio and asked to repeat what was said. Speech LLMs normally feed the audio in at layer 0, in place of word
embeddings. [L3Voice](https://arxiv.org/abs/2612.14970) ([code](https://github.com/aswincsekar/l3-voice)) reports that
layer 3 works far better, on question answering and tool calls. This stage asks whether that holds for
**transcription WER**, on the court data and with the same scorer as stage 4.

```
clip -> Whisper large-v3-turbo encoder (frozen) -> bridge (17.7 M weights, trained)
     -> hidden states of Qwen3.5-4B just before layer L (frozen) -> transcript
```

| step | file | output |
|---|---|---|
| 1. encode | `features.py` | Whisper frames, stored once, so every layer trains on the same inputs |
| 2. closed-form map | `fit_ridge.py` | `ridge_L<layer>.pt`: the linear map the bridge starts from, one per layer |
| 3. train | `train.py` | `L<layer>.pt`, lowest dev loss; `--kl` adds the paper's distillation loss |
| 4. score | `evaluate.py`, `compare_layers.py` | transcripts, WER, and difference from layer 0 with a 95% interval |

```bash
pip install -e ".[speech_llm]"
HOURS=0.5 EVAL_HOURS=0.05 bash sc_asr/stage_5_speech_llm/run.sh ~/sc_asr_data "0 3" 30   # smoke test
bash sc_asr/stage_5_speech_llm/run.sh ~/sc_asr_data                                      # layers 0 1 3 6
python -m pytest sc_asr/stage_5_speech_llm                                               # no GPU or downloads
```

On Kaggle, `make_kaggle.py` packs all of this into one notebook (T4 x2, one layer per card at a time).

## What differs from the paper

- **The layers are compared on equal terms.** In the paper's code the layer 3 bridge starts from the closed-form map
  and gets 1 500 steps of cross-entropy and then 1 000 of distillation; the layer 0 bridge starts from random weights,
  without the map, and gets 1 500 steps of distillation only. Here every layer gets its own closed-form map, the
  same starting weights, clips, order and number of steps.
- **Trained on transcription only.** No question answering, tool calls or synthetic voices.
- **Padding is masked inside the bridge**, so a clip's result does not depend on its batch. For a single clip the
  output equals the original's, and the released L3Voice checkpoint loads in `evaluate.py`.

## Measured so far

LibriSpeech test-clean, every fifth clip of stage 4's 1 000 (200 clips), scored with `textnorm.scoring`:

| model | WER |
|---|---|
| Conformer-CTC large, original | 0.0202 |
| Conformer-CTC large, final court adapter | 0.0284 |
| L3Voice-4B as released (layer 3) | 0.0475 |

**Pilot of the layer comparison** on the same 200 clips, with a small LLM (Qwen3.5-0.8B), trained on CPU on 1.73 h of
LibriSpeech dev-clean, 300 steps of 4 clips, one seed. Outputs: [`results/speech-llm-pilot/`](../../results/speech-llm-pilot/).

| injection layer | steps | dev loss at the end | WER |
|---|---|---|---|
| 0 | 300 | 4.239 | 1.294 |
| 0 | 1000 | 4.240 | 1.424 |
| 3 | 300 | 0.309 | **0.074** |
| 6 | 300 | 0.359 | 0.088 (+0.014 [+0.006, +0.022] against layer 3) |

Layer 0 did not learn to use the audio, and 3.3 times the steps did not help. Its code path works: given the true text
states at layer 0 the LLM repeats the text (loss 0.033, layer 3: 0.031), and the bridge can memorise four clips there
(loss under 0.001 in 120 steps; layer 3 needs about 30). So in this setup layer 0 is much harder to train. Only one
learning rate was tried in the comparison, and only 1.73 h of speech, so this does not show that layer 0 cannot work.
The interval covers the choice of clips, not a second training run.

No court result yet: the sweep needs a GPU, and it has not been run on one.
