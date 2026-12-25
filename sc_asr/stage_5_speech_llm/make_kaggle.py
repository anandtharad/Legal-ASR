"""
Writes the layer sweep as one Kaggle notebook with this repo's code inside it, so nothing has to be cloned.
On Kaggle: New Notebook > File > Import, Accelerator "GPU T4 x2", Internet on, add the court audio as input if you
have it there, then Save & Run All.
With --csv the hearings CSV goes into the notebook too, which then downloads the audio itself: keep that notebook private.
Run: python -m sc_asr.stage_5_speech_llm.make_kaggle speech_llm_sweep.ipynb [--csv hearings.csv] [--smoke]
"""

import base64
import io
import json
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SETUP = '''# Settings
LAYERS = "{layers}"      # injection layers to compare; the first is the baseline
STEPS = {steps}
HOURS = {hours}              # training speech; the stored frames take 0.92 GB an hour
LLM = "{llm}"
EVAL_HOURS = "{eval_hours}"         # "" scores on all of dev, test and LibriSpeech

import base64, glob, io, json, os, subprocess, tarfile
from pathlib import Path
CODE = """{code}"""
HEARINGS = """{csv}"""      # the hearings CSV, if it was packed in
os.makedirs("/kaggle/working/repo", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE))).extractall("/kaggle/working/repo", filter="data")
os.chdir("/kaggle/working/repo")
if HEARINGS:
    Path("/tmp/hearings.csv").write_bytes(base64.b64decode(HEARINGS))
def sh(cmd, **env):
    subprocess.run(["bash", "-c", "set -o pipefail; " + cmd], check=True, env={{**os.environ, "TQDM_DISABLE": "1", **env}})
sh("nvidia-smi -L; df -h /tmp /kaggle/working; pip install -q -U 'transformers>=5.27' accelerate soundfile")
'''

DATA = '''# Speech: the court clips if this notebook has them, otherwise LibriSpeech
ROOT = Path("/tmp/data"); (ROOT / "manifests").mkdir(parents=True, exist_ok=True)
found = {Path(f).stem: f for f in glob.glob("/kaggle/input/**/*.mp3", recursive=True)}
csvs = glob.glob("/tmp/hearings.csv") + glob.glob("/kaggle/input/**/*hearing*.csv", recursive=True)
clips = {Path(f).stem: f for f in glob.glob("/kaggle/input/**/*.flac", recursive=True)}
from sc_asr.stage_3_process.create_and_filter_manifest import published_spans
spans = published_spans()
need = {r["hearing_id"] for rows in spans.values() for r in rows}
ids = [r["span_id"] for rows in spans.values() for r in rows]
if sum(i in clips for i in ids) > 0.95 * len(ids):
    SPEECH = "court clips"
    for s, rows in spans.items():
        (ROOT / "manifests" / f"{s}_manifest.jsonl").write_text("".join(json.dumps(
            {"audio_filepath": clips[r["span_id"]], "duration": r["duration_s"], "text": r["text"],
             "clean": int(r["clean"]), "span_id": r["span_id"]}) + "\\n" for r in rows if r["span_id"] in clips))
elif need <= found.keys() or csvs:
    SPEECH = "court hearings"
    (ROOT / "audio_raw").mkdir(exist_ok=True)
    if need <= found.keys():
        for h in need:
            if not (ROOT / "audio_raw" / f"{h}.mp3").exists():
                os.symlink(found[h], ROOT / "audio_raw" / f"{h}.mp3")
    else:
        sh(f"python -m sc_asr.stage_1_fetch.fetch '{csvs[0]}' {ROOT} --what audio")
    sh(f"bash sc_asr/stage_3_process/run.sh {ROOT} --published")
else:
    SPEECH = "LibriSpeech"
    import random, soundfile as sf
    def rows(name):
        d = ROOT / name; d.mkdir(exist_ok=True)
        sh(f"wget -qO- https://openslr.trmal.net/resources/12/{name}.tar.gz | tar xz -C {d}")
        out = []
        for t in sorted(d.rglob("*.trans.txt")):
            for line in t.read_text().splitlines():
                u, _, text = line.partition(" ")
                f = t.parent / f"{u}.flac"
                out.append({"audio_filepath": str(f), "text": text.strip().lower(), "duration": round(sf.info(str(f)).duration, 3)})
        return out
    dev, test = rows("dev-clean"), rows("test-clean")
    random.Random(0).shuffle(dev)
    for s, r in (("train", rows("train-clean-100")), ("dev", dev[:400]), ("test", sorted(test, key=lambda r: r["duration"])[::3])):
        (ROOT / "manifests" / f"{s}_manifest.jsonl").write_text("".join(json.dumps(x) + "\\n" for x in r))
print("training and testing on:", SPEECH)
'''

RUN = '''# The sweep. Checkpoints and transcripts land in /kaggle/working/speech_llm
import time
t0 = time.time()
sh(f"bash sc_asr/stage_5_speech_llm/run.sh {ROOT} '{LAYERS}' {STEPS} 2>&1 | grep -v 'falling back to its reference'",
   LLM=LLM, HOURS=str(HOURS), EVAL_HOURS=EVAL_HOURS, OUT="/kaggle/working/speech_llm", LIBRISPEECH="0" if SPEECH == "LibriSpeech" else "1")
print(f"{(time.time() - t0) / 60:.0f} minutes")
'''


def notebook(layers, steps, hours, llm, csv=None, eval_hours=""):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in sorted([*(REPO / "sc_asr").rglob("*.py"), *(REPO / "sc_asr").rglob("*.sh"), *(REPO / "sc_asr").rglob("*.json")]):
            tar.add(f, f.relative_to(REPO))
    code = base64.b64encode(buf.getvalue()).decode()
    cells = [SETUP.format(layers=layers, steps=steps, hours=hours, llm=llm, code=code, eval_hours=eval_hours,
                          csv=base64.b64encode(Path(csv).read_bytes()).decode() if csv else ""), DATA, RUN]
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}},
            "cells": [{"cell_type": "code", "id": f"c{i}", "metadata": {}, "outputs": [], "execution_count": None,
                       "source": c.splitlines(keepends=True)} for i, c in enumerate(cells)]}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Write the layer sweep as a self-contained Kaggle notebook.")
    p.add_argument("out")
    p.add_argument("--layers", default="0 1 3 6")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--hours", type=float, default=12)
    p.add_argument("--llm", default="Qwen/Qwen3.5-4B")
    p.add_argument("--csv", help="hearings CSV to pack in")
    p.add_argument("--smoke", action="store_true", help="two layers, 30 steps, 0.5 h of speech: shows the real speed")
    a = p.parse_args()
    if a.smoke:
        a.layers, a.steps, a.hours = "0 3", 30, 0.5
    Path(a.out).write_text(json.dumps(notebook(a.layers, a.steps, a.hours, a.llm, a.csv, "0.05" if a.smoke else ""), indent=1))
    print(f"wrote {a.out}")
