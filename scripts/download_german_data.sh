#!/bin/bash
# Download and extract German Common Voice (cv-corpus-24.0, 2025-12-05) from Mozilla Data Collective.
# Usage: MDC_API_KEY=your_key bash scripts/download_german_data.sh
set -e

: "${MDC_API_KEY:?Set MDC_API_KEY to your Mozilla Data Collective API key}"
DOWNLOAD_DIR="./asr_datasets"
DST_DIR="$DOWNLOAD_DIR/german_common_voice"
ARCHIVE="$DOWNLOAD_DIR/cv-corpus-24.0-2025-12-05-de.tar.gz"
mkdir -p "$DOWNLOAD_DIR" "$DST_DIR"

RESPONSE=$(curl -s -X POST "https://datacollective.mozillafoundation.org/api/datasets/cmj8u3p05005xnxxbqah56m27/download" \
  -H "Authorization: Bearer $MDC_API_KEY" -H "Content-Type: application/json")
DOWNLOAD_URL=$(echo "$RESPONSE" | jq -r '.downloadUrl')
curl -L -o "$ARCHIVE" "$DOWNLOAD_URL"
tar -xvzf "$ARCHIVE" -C "$DST_DIR"
