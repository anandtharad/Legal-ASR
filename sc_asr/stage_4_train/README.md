# Stage 4 — Train and evaluate

Trains the final model with NeMo's own adapter script and scores it.

| step | what runs | output |
|---|---|---|
| 1. train | NeMo `examples/asr/asr_adapters/train_asr_adapter.py` | `runs/adapter/<date>/checkpoints/` (3 best by dev WER, best as `.nemo`) |
| 2. average | NeMo `scripts/checkpoint_averaging/checkpoint_averaging.py` | `...-averaged.nemo` |
| 3. evaluate | `evaluate.py` | `runs/eval_{base,best,averaged}.json` |

```bash
bash sc_asr/stage_4_train/run.sh ~/sc_asr_data        # the final model (10 epochs)
bash sc_asr/stage_4_train/run.sh ~/sc_asr_data 1      # 1-epoch smoke test first
```

**The final model's settings** (all set in `run.sh`): `nvidia/stt_en_conformer_ctc_large`,
NeMo LinearAdapter dim 64 on every encoder layer (about 1% of the weights trainable),
SpecAugment on (2 frequency and 10 time masks), AdamW lr 1e-3, weight decay 1e-3,
cosine schedule with 100 warm-up steps, batch 2 x 4 accumulation, bf16, 10 epochs.
NeMo keeps the 3 checkpoints with the lowest dev WER; those 3 are averaged.

Note: NeMo's adapter config ships with SpecAugment switched off (0 masks), so `run.sh`
sets the masks explicitly. Its script keeps the model in training mode after freezing,
so SpecAugment and dropout are active and BatchNorm stays frozen.

**Scoring** (`evaluate.py`): WER on the test manifest, for all spans and for the
NED < 0.02 ("clean") spans, and on 1 000 LibriSpeech test-clean utterances to measure
how much general English the model kept. Both sides are normalised with
`sc_asr/textnorm.py` (`scoring`: numbers to digits, contractions expanded), so a
spelling convention is not counted as an error. Score any model on its own:

```bash
python -m sc_asr.stage_4_train.evaluate ~/sc_asr_data runs/adapter/.../model.nemo --out eval.json --predictions preds/
```

`--predictions` also saves every test span's and LibriSpeech utterance's reference and output
(`preds/test.jsonl`, `preds/librispeech.jsonl`); `run.sh` does this for the base, best and averaged models.

**Comparing runs** (`compare_runs.py`): re-scores every run folder under `results/` from its saved
per-span outputs (`predictions/`, `librispeech/`) with one normaliser and prints one table (the
README's numbers come from it):

```bash
python -m sc_asr.stage_4_train.compare_runs
```

Training needs a GPU; evaluation also runs on CPU. Both need `pip install "nemo_toolkit[asr]"`. `run.sh` clones the NeMo repo at the
installed version into `./NeMo` (or `$NEMO_DIR`) the first time, because the training
scripts are in the repo, not in the pip package.
