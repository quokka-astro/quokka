#!/bin/bash
# Read-only git for the regression agent: log / show / diff in the Quokka clone only.
# Rejects options that write files or run programs.
set -euo pipefail
. "$(dirname "$0")/env.sh"               # QR = deployment root; the test clone is QR/quokka
case "${1:-}" in log|show|diff) ;; *) echo "usage: $0 log|show|diff [args]"; exit 2;; esac
for a in "$@"; do
  case "$a" in
    --output*|-o|--ext-diff|--textconv|-c|--exec*|--upload-pack*|--config*) echo "option not allowed: $a"; exit 2;;
  esac
done
exec git -C "$QR/quokka" --no-pager -c core.pager=cat "$@" --no-ext-diff
