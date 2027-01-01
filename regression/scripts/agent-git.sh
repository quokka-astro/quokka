#!/bin/bash
# Read-only git for the regression agent: log / show / diff in the Quokka clone only.
# Rejects options that write files or run programs, and paths outside the clone.
set -euo pipefail
. "$(dirname "$0")/env.sh"               # QR = deployment root; the test clone is QR/quokka
case "${1:-}" in log|show|diff) ;; *) echo "usage: $0 log|show|diff [args]"; exit 2;; esac
sub="$1"; shift
for a in "$@"; do
  case "$a" in
    # --no-index would let `diff` read any file on the host (secrets/ included)
    --output*|-o|--ext-diff|--textconv|-c|--exec*|--upload-pack*|--config*|--no-index*) echo "option not allowed: $a"; exit 2;;
    # a path outside the clone makes `git diff` fall back to --no-index on its own
    /*|"~"*|..|../*|*/..|*/../*) echo "path outside the Quokka clone not allowed: $a"; exit 2;;
  esac
done
# --no-ext-diff / --no-textconv right after the subcommand, before any revision, pathspec or `--`:
# a configured external diff or textconv driver would otherwise run a program
exec git -C "$QR/quokka" --no-pager -c core.pager=cat "$sub" --no-ext-diff --no-textconv "$@"
