# Stage 3 — Process

Turns the training targets from stage 2 into training data, in one step (`create_and_filter_manifest.py`):

1. **filter** (`filters.py`): keep a span if its target's NED against the transcript window is
   below 0.15 (train, dev) or 0.20 (test), it has no digits, it is not faster than 8 words a
   second, and it is not a model loop. `clean` marks NED < 0.02;
2. **split** (`splits.json`): by case group, so every hearing of a case lands in the same split.
   Dev and test groups are listed in the file; everything else is train;
3. **cut** one 16 kHz flac clip per span from the hearing's mp3;
4. **write** NeMo manifests: `manifests/{train,dev,test}_manifest.jsonl`, and the kept spans to
   `proc/{train,dev,test}.jsonl` (the `data/proc` files of the published dataset). It stops if a target
   holds a character the model cannot write, or if a case lands in two splits.

```bash
bash sc_asr/stage_3_process/run.sh ~/sc_asr_data              # from your own stage 2 targets
bash sc_asr/stage_3_process/run.sh ~/sc_asr_data --published  # from the published dataset
```

With `--published` the spans of the Hugging Face dataset (`data/proc`, already filtered and split) are used,
so only stage 1 (the mp3s) is needed before this stage.
