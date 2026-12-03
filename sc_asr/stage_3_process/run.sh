#!/usr/bin/env bash
# Stage 3 - Process: filter the targets, split them by case, cut the clips, write the manifests.
#
# Usage:
#   bash sc_asr/stage_3_process/run.sh <data_root> [--published]
#
# Example:
#   bash sc_asr/stage_3_process/run.sh ~/sc_asr_data              # from your own stage 2 targets
#   bash sc_asr/stage_3_process/run.sh ~/sc_asr_data --published  # from the published dataset
#
# Output: <root>/clips/<hearing>/<span>.flac and <root>/manifests/{train,dev,test}_manifest.jsonl
# Needs ffmpeg. Safe to re-run: existing clips are reused.

set -euo pipefail

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; }
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then usage; exit 0; fi
if [ $# -lt 1 ]; then usage; exit 1; fi

ROOT="$(realpath -m "$1")"
cd "$(dirname "$0")/../.."

echo "== filter, split, cut clips, write manifests"
python -m sc_asr.stage_3_process.create_and_filter_manifest "$ROOT" ${2:-} || {
    echo "Some clips failed to cut (see above). Re-run to retry."
    exit 1
}

echo
echo "Stage 3 done. Manifests are in $ROOT/manifests"
