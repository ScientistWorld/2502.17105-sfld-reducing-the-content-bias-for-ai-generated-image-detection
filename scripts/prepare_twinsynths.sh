#!/bin/bash
# Prepare the public TwinSynths benchmark archive and source-balanced manifest.

set -euo pipefail

cd /home/user

ZIP=${TWINSYNTHS_ZIP:-data/downloads/TwinSynths/TwinSynths.zip}
EXTRACT_DIR=${TWINSYNTHS_EXTRACT_DIR:-data/downloads/TwinSynths/extracted}
MANIFEST=${TWINSYNTHS_MANIFEST:-data/manifests/twinsynths_eval.csv}
MAX_PER_SOURCE_LABEL=${MAX_PER_SOURCE_LABEL:-512}

if [ ! -f "$ZIP" ]; then
  echo "missing $ZIP; run scripts/download.sh on an internet-enabled node first" >&2
  exit 1
fi

if [ ! -f "$EXTRACT_DIR/.extracted" ]; then
  rm -rf "$EXTRACT_DIR"
  mkdir -p "$EXTRACT_DIR"
  unzip -q "$ZIP" -d "$EXTRACT_DIR"
  touch "$EXTRACT_DIR/.extracted"
fi

manifest_args=(
  --root "$EXTRACT_DIR/TwinSynths"
  --out "$MANIFEST"
)

if [ "$MAX_PER_SOURCE_LABEL" != "0" ]; then
  manifest_args+=(--max-per-source-label "$MAX_PER_SOURCE_LABEL")
fi

python data/twinsynths_manifest.py "${manifest_args[@]}"
