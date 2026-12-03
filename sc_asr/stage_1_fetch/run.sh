#!/usr/bin/env bash
# Stage 1 - Fetch: list the hearings, then download their transcripts and audio.
#
# Usage:
#   bash sc_asr/stage_1_fetch/run.sh <hearings.csv> <data_root> [all|audio|transcripts]
#
# Example:
#   bash sc_asr/stage_1_fetch/run.sh hearings.csv ~/sc_asr_data
#
# Output:
#   <data_root>/transcripts/<id>.pdf
#   <data_root>/audio_raw/<id>.mp3
# Safe to re-run: finished files are skipped and broken downloads resume.

set -euo pipefail

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; }
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then usage; exit 0; fi
if [ $# -lt 2 ]; then usage; exit 1; fi

CSV="$(realpath "$1")"
ROOT="$(realpath -m "$2")"
WHAT="${3:-all}"

# Run from the repo root so `python -m sc_asr...` works from anywhere.
cd "$(dirname "$0")/../.."

echo "== 1/2 catalog"
python -m sc_asr.stage_1_fetch.catalog "$CSV"

echo
echo "== 2/2 fetch ($WHAT)"
python -m sc_asr.stage_1_fetch.fetch "$CSV" "$ROOT" --what "$WHAT" || {
    echo "Some downloads failed (listed above). Re-run the same command to retry."
    exit 1
}

echo
echo "Stage 1 done. Files are in $ROOT/transcripts and $ROOT/audio_raw"
