#!/usr/bin/env bash
# Stage 5 - Speech LLM: does writing the audio into a deeper layer of a frozen LLM transcribe better than layer 0?
# Trains the same small bridge once per injection layer, on the same clips, and compares their WER.
#
# Usage:
#   bash sc_asr/stage_5_speech_llm/run.sh <data_root> [layers] [steps]
#
# Example:
#   bash sc_asr/stage_5_speech_llm/run.sh ~/sc_asr_data                    # layers 0 1 3 6, 1500 steps each
#   HOURS=2 bash sc_asr/stage_5_speech_llm/run.sh ~/sc_asr_data "0 3" 50   # smoke test
#
# Settings (environment): LLM (default Qwen/Qwen3.5-4B; Qwen/Qwen3.5-0.8B for a small GPU), HOURS of training
# speech (default: all; the stored frames take 0.92 GB an hour), BATCH (default 8), OUT (default runs/speech_llm),
# LIBRISPEECH=0 to skip the general-English test, RIDGE=1 to also score the untrained closed-form maps,
# EVAL_HOURS to use only that much of dev, test and LibriSpeech (smoke tests).
#
# Needs a GPU (several: one layer each at the same time), pip install -e ".[speech_llm]", and <root>/manifests from stage 3.
# Output: $OUT/ridge_L*.pt, $OUT/L*.pt, $OUT/predictions/{test,librispeech}/*.jsonl. Finished layers are skipped.

set -euo pipefail

usage() { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; }
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then usage; exit 0; fi
if [ $# -lt 1 ]; then usage; exit 1; fi

ROOT="$(realpath -m "$1")"
LAYERS="${2:-0 1 3 6}"
STEPS="${3:-1500}"
cd "$(dirname "$0")/../.."
LLM="${LLM:-Qwen/Qwen3.5-4B}"
OUT="${OUT:-runs/speech_llm}"
FEATURES="$ROOT/features"
RUN="python -m sc_asr.stage_5_speech_llm"

echo "== 1/4 Whisper encoder frames"
if [ "${LIBRISPEECH:-1}" != 0 ] && [ ! -f "$ROOT/manifests/librispeech_manifest.jsonl" ]; then
    python - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
from sc_asr.stage_4_train.evaluate import librispeech_rows
root = Path(sys.argv[1])
(root / "manifests" / "librispeech_manifest.jsonl").write_text(
    "".join(json.dumps(r) + "\n" for r in librispeech_rows(root / "librispeech")))
PY
fi
TRAIN="$FEATURES/train${HOURS:+_${HOURS}h}"
$RUN.features "$ROOT/manifests/train_manifest.jsonl" "$TRAIN" ${HOURS:+--hours "$HOURS"}
SETS="test"
[ "${LIBRISPEECH:-1}" = 0 ] || SETS="test librispeech"
[ -z "${EVAL_HOURS:-}" ] || FEATURES="$FEATURES/eval_${EVAL_HOURS}h"
for s in dev $SETS; do
    $RUN.features "$ROOT/manifests/${s}_manifest.jsonl" "$FEATURES/$s" ${EVAL_HOURS:+--hours "$EVAL_HOURS"}
done

echo "== 2/4 closed-form maps for layers $LAYERS"
$RUN.fit_ridge "$TRAIN" "$FEATURES/dev" "$OUT" --layers $LAYERS --llm "$LLM"

GPUS="$(python -c 'import torch; print(max(1, torch.cuda.device_count()))')"
echo "== 3/4 train the bridge for each layer ($STEPS steps, $GPUS at a time)"
# Processes that load the LLM at the same time clash in sigstore's shared folders (FileExistsError on root.json), so
# each GPU gets its own. The Hugging Face cache stays shared: the model is downloaded once.
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
own_folders() {    # own_folders <gpu>
    export XDG_DATA_HOME="${TMPDIR:-/tmp}/speech_llm_gpu$1/data" XDG_CACHE_HOME="${TMPDIR:-/tmp}/speech_llm_gpu$1/cache"
    mkdir -p "$XDG_DATA_HOME" "$XDG_CACHE_HOME"
}
train_every() {    # train_every <gpu>: this GPU's share of the layers, one after another
    local i=0 l
    for l in $LAYERS; do
        if [ $((i++ % GPUS)) != "$1" ]; then continue; fi
        if [ -f "$OUT/L$l.done" ]; then echo "  L$l done, skipped"; continue; fi
        CUDA_VISIBLE_DEVICES="$1" $RUN.train "$TRAIN" "$FEATURES/dev" "$OUT" --layer "$l" --llm "$LLM" \
            --steps "$STEPS" --batch-size "${BATCH:-8}" || return 1
        touch "$OUT/L$l.done"
    done
}
PIDS=""
for g in $(seq 0 $((GPUS - 1))); do (own_folders "$g"; train_every "$g") & PIDS="$PIDS $!"; done
for p in $PIDS; do wait "$p"; done

echo "== 4/4 evaluate"
score() {    # score <gpu> <set>: this GPU's share of the layers
    local i=0 l ckpts=""
    for l in $LAYERS; do
        if [ $((i++ % GPUS)) != "$1" ]; then continue; fi
        ckpts="$ckpts $OUT/L$l.pt"
        if [ "${RIDGE:-0}" != 0 ]; then ckpts="$ckpts $OUT/ridge_L$l.pt"; fi
    done
    if [ -z "$ckpts" ]; then return 0; fi
    CUDA_VISIBLE_DEVICES="$1" $RUN.evaluate "$FEATURES/$2" $ckpts --out "$OUT/predictions"
}
for s in $SETS; do
    PIDS=""
    for g in $(seq 0 $((GPUS - 1))); do (own_folders "$g"; score "$g" "$s") & PIDS="$PIDS $!"; done
    for p in $PIDS; do wait "$p"; done
    echo; echo "$s"
    $RUN.compare_layers "$OUT/predictions/$s" --baseline "L${LAYERS%% *}"
done
