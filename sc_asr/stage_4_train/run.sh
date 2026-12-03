#!/usr/bin/env bash
# Stage 4 - Train and evaluate the final model with NeMo's own scripts:
# Conformer-CTC large + a dim-64 LinearAdapter, SpecAugment on, 10 epochs,
# then the 3 best checkpoints (by dev WER) averaged.
#
# Usage:
#   bash sc_asr/stage_4_train/run.sh <data_root> [epochs]
#
# Example:
#   bash sc_asr/stage_4_train/run.sh ~/sc_asr_data        # the final model, 10 epochs
#   bash sc_asr/stage_4_train/run.sh ~/sc_asr_data 1      # 1-epoch smoke test
#
# Needs a GPU, nemo_toolkit[asr] installed, and <root>/manifests from stage 3.
# NeMo's training scripts live in its git repo, not in the pip package: this
# clones the repo at the installed version into $NEMO_DIR (default ./NeMo).
#
# Output: runs/adapter/<date>/checkpoints/*.nemo (best and -averaged) and
# runs/eval_{base,best,averaged}.json (test WER and LibriSpeech WER) and runs/predictions/<model>/
# {test,librispeech}.jsonl (every utterance's reference and output).

set -euo pipefail

usage() { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; }
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then usage; exit 0; fi
if [ $# -lt 1 ]; then usage; exit 1; fi

ROOT="$(realpath -m "$1")"
EPOCHS="${2:-10}"
cd "$(dirname "$0")/../.."
REPO="$(pwd)"
OUT="$REPO/runs"
NEMO_DIR="${NEMO_DIR:-$REPO/NeMo}"
MODEL="nvidia/stt_en_conformer_ctc_large"

if [ ! -d "$NEMO_DIR" ]; then
    VERSION="$(python -c 'import nemo; print(nemo.__version__)')"
    echo "== cloning NeMo v$VERSION (for its training scripts)"
    git clone --depth 1 --branch "v$VERSION" https://github.com/NVIDIA/NeMo "$NEMO_DIR"
fi

echo "== 1/3 train ($EPOCHS epochs)"
python "$NEMO_DIR/examples/asr/asr_adapters/train_asr_adapter.py" \
    name=adapter \
    model.pretrained_model="$MODEL" \
    model.adapter.adapter_name=court \
    model.adapter.adapter_type=linear \
    model.adapter.linear.in_features=512 \
    model.adapter.linear.dim=64 \
    model.spec_augment.freq_masks=2 \
    model.spec_augment.time_masks=10 \
    model.spec_augment.freq_width=27 \
    model.spec_augment.time_width=0.05 \
    model.train_ds.manifest_filepath="$ROOT/manifests/train_manifest.jsonl" \
    model.train_ds.batch_size=2 \
    model.train_ds.num_workers=4 \
    +model.train_ds.min_duration=0.8 \
    +model.train_ds.max_duration=20.5 \
    model.validation_ds.manifest_filepath="$ROOT/manifests/dev_manifest.jsonl" \
    model.validation_ds.batch_size=16 \
    model.validation_ds.num_workers=4 \
    model.optim.lr=1e-3 \
    model.optim.weight_decay=1e-3 \
    model.optim.sched.warmup_steps=100 \
    model.optim.sched.warmup_ratio=null \
    model.optim.sched.min_lr=1e-6 \
    trainer.devices=1 \
    trainer.max_epochs="$EPOCHS" \
    trainer.max_steps=-1 \
    trainer.accumulate_grad_batches=4 \
    trainer.gradient_clip_val=1.0 \
    trainer.precision=bf16-mixed \
    exp_manager.exp_dir="$OUT" \
    exp_manager.checkpoint_callback_params.save_top_k=3

# NeMo saves the best checkpoint as a .nemo beside the 3 best .ckpt files.
BEST="$(ls -t "$OUT"/adapter/*/checkpoints/*.nemo | grep -v -- '-averaged.nemo' | head -1)"

echo
echo "== 2/3 average the 3 best checkpoints"
# NeMo's averaging script predates PyTorch 2.6, which loads checkpoints "weights only" by
# default and rejects NeMo's; these are this run's own checkpoints, so allow a full load.
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python "$NEMO_DIR/scripts/checkpoint_averaging/checkpoint_averaging.py" "$BEST"
AVERAGED="${BEST%.nemo}-averaged.nemo"

echo
echo "== 3/3 evaluate: test set (all and clean spans) and LibriSpeech"
python -m sc_asr.stage_4_train.evaluate "$ROOT" "$MODEL"    --out "$OUT/eval_base.json" --predictions "$OUT/predictions/base"
python -m sc_asr.stage_4_train.evaluate "$ROOT" "$BEST"     --out "$OUT/eval_best.json" --predictions "$OUT/predictions/best"
python -m sc_asr.stage_4_train.evaluate "$ROOT" "$AVERAGED" --out "$OUT/eval_averaged.json" --predictions "$OUT/predictions/averaged"

echo
python - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
base = json.load(open(f"{out}/eval_base.json"))
print(f"{'model':10} {'test all':>9} {'test clean':>11} {'LibriSpeech':>12} {'retention':>10}")
for name in ("base", "best", "averaged"):
    r = json.load(open(f"{out}/eval_{name}.json"))
    print(f"{name:10} {r['test_wer']:9.5f} {r['test_clean_wer']:11.5f} {r['librispeech_wer']:12.5f} "
          f"{r['librispeech_wer'] / base['librispeech_wer']:9.2f}x")
PY

echo
echo "Stage 4 done. Best model: $BEST"
echo "Averaged model: $AVERAGED"
