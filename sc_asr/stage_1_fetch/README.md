# Stage 1 — Fetch

Reads the assignment CSV and downloads every hearing's transcript PDF and audio.

| step | file | input | output |
|---|---|---|---|
| 1. catalog | `catalog.py` | assignment CSV | list of 24 hearings (82.25 h, 15 cases) |
| 2. fetch | `fetch.py` | the same CSV | `<root>/transcripts/<id>.pdf`, `<root>/audio_raw/<id>.mp3` |

Run the whole stage:

```bash
bash sc_asr/stage_1_fetch/run.sh hearings.csv ~/sc_asr_data
```

or each step on its own:

```bash
python -m sc_asr.stage_1_fetch.catalog hearings.csv
python -m sc_asr.stage_1_fetch.fetch hearings.csv ~/sc_asr_data
```

Both accept `--help`. The audio is about 6 GB, so run `fetch` on the machine
that will process it. Re-running is safe: finished files are skipped and
broken downloads resume.
