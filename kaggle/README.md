# Running this on Kaggle

Three notebooks, in order. The first needs nothing but the repo; the other two need a GPU and the
hearing CSV.

| notebook | accelerator | needs | time |
|---|---|---|---|
| [`00_verify_cpu.ipynb`](00_verify_cpu.ipynb) | None | internet on | ~2 min |
| [`01_curate_gpu.ipynb`](01_curate_gpu.ipynb) | T4 x2 or P100 | `HF_TOKEN` secret, the hearing CSV | ~45-60 min for 2 hearings |
| [`02_train_gpu.ipynb`](02_train_gpu.ipynb) | T4 x2 or P100 | the manifests from 01 | minutes at 1 epoch; ~5.6 h for the published 10-epoch run |

## Session setup

- **Internet: On** (`Notebook options` in the right-hand panel). Off by default; without it the
  `git clone`, the pip installs and the model downloads all fail.
- **Accelerator**: `GPU T4 x2`. Stage 2.3 runs one model at a time, so the second card only helps
  if you split the hearings across two sessions. Stage 4 trains on one card.
- **Secrets**: `Add-ons -> Secrets -> Add secret`, name `HF_TOKEN`. BODHAN is a gated model, so
  step 2.3 fails without it. Accept the model's licence on its Hugging Face page first.
- **GPU quota** is about 30 hours a week and a session is capped at 12 hours. The published
  10-epoch run on 24.95 h took 5.6 h on one T4, so it fits one session with room to spare.

## Where to put things

| path | size | survives the session |
|---|---|---|
| `/kaggle/working` | 20 GB | yes, saved with the notebook |
| `/kaggle/temp` | ~73 GB | no, wiped when the session ends |
| `/kaggle/input/<dataset>` | read-only | yes |

The data root wants about 16 GB for all 24 hearings (audio plus clips), which is over the
`/kaggle/working` limit, so the notebooks put it in `/kaggle/temp` and copy only the manifests and
the evaluation output back to `/kaggle/working`.

**Upload the audio once as a Kaggle Dataset.** Re-downloading 82 h of mp3 from Dropbox at the start
of every session wastes most of a GPU slot. Fetch it once (locally or in a CPU session), then
`Create -> New Dataset` from the mp3 folder and add it as an input. The hearing CSV is small enough
to go in its own dataset next to it.

## Reproducing the published model

Stage 2 is the expensive part and its output is already published, so there is no need to re-run it:

```bash
# stage 1 for the audio, then stage 3 straight from the published spans
python -m sc_asr.stage_1_fetch.fetch hearings.csv $ROOT --what audio
bash sc_asr/stage_3_process/run.sh $ROOT --published
bash sc_asr/stage_4_train/run.sh $ROOT 10
```

`--published` pulls `data/proc/{train,dev,test}.jsonl` from
[AnandTharad/Legal-ASR](https://huggingface.co/datasets/AnandTharad/Legal-ASR), so stage 3 only has
to cut the clips. It still needs every hearing's mp3 in `$ROOT/audio_raw`, because the clips are cut
from the long recordings.

## The install is the fragile part

`nemo_toolkit[asr]` on top of Kaggle's pre-installed torch is what breaks between image versions.
Notebook 02 prints the `nemo`, `torch` and CUDA versions it ended up with: write them down and pin
them in `pyproject.toml` once a combination works. If `import nemo.collections.asr` fails straight
after the install, restart the session and run the import first, before anything else touches torch.

`run.sh` clones the NeMo git repo at the installed version, because NeMo's adapter training script
(`examples/asr/asr_adapters/train_asr_adapter.py`) ships in the repo and not in the pip package.
Set `NEMO_DIR` to reuse a clone.
