#!/usr/bin/env bash
# Stage 2 - Curate: turn the downloaded PDFs and audio into training targets.
#
# Usage:
#   bash sc_asr/stage_2_curate/run.sh <data_root>
#
# Example:
#   bash sc_asr/stage_2_curate/run.sh ~/sc_asr_data
#
# Steps:
#   1. transcripts   <root>/transcripts/*.pdf -> <root>/reference/*.json
#   2. audio         <root>/audio_raw/*.mp3   -> <root>/audio_16k/*.wav -> <root>/spans/*.json
#   3. transcribe    spans -> <root>/hypothesis/*.<model>.jsonl  (GPU; Whisper, Hima, BODHAN)
#   4. align         hypotheses + reference -> <root>/aligned/*.jsonl
#   5. targets       aligned rows -> <root>/targets/*.jsonl (the training text)
# Needs HF_TOKEN set (BODHAN is a gated model). Safe to re-run: finished work is skipped.

set -euo pipefail

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then usage; exit 0; fi
if [ $# -lt 1 ]; then usage; exit 1; fi

ROOT="$(realpath -m "$1")"
cd "$(dirname "$0")/../.."

echo "== 1/6 transcripts"
python -m sc_asr.stage_2_curate.step_1_transcripts.transcript "$ROOT" || {
    echo "Some transcripts failed to parse (listed above)."
    exit 1
}

echo
echo "== 2/6 audio: mp3 -> 16 kHz wav"
python -m sc_asr.stage_2_curate.step_2_audio.prep "$ROOT" || {
    echo "Some conversions failed (listed above)."
    exit 1
}

echo
echo "== 3/6 audio: wav -> speech spans"
python -m sc_asr.stage_2_curate.step_2_audio.segment "$ROOT"

echo
echo "== 4/6 transcribe (GPU)"
python -m sc_asr.stage_2_curate.step_3_transcribe.transcribe "$ROOT" --models whisper hima bodhan

echo
echo "== 5/6 align with the transcript"
python -m sc_asr.stage_2_curate.step_4_align.align "$ROOT" || {
    echo "Some hearings could not be aligned (listed above)."
    exit 1
}

echo
echo "== 6/6 targets"
python -m sc_asr.stage_2_curate.step_5_targets.curate "$ROOT"

echo
echo "Stage 2 done. Training targets are in $ROOT/targets"
