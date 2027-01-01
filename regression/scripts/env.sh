#!/bin/bash
# Sourced by the qreg scripts. Separates the code from the deployment:
#   QREG_CODE    the regression/ directory these scripts live in (a Quokka checkout used only
#                for its code; never the test clone <root>/quokka that qreg checks out per commit)
#   QR           the deployment root (QR_ROOT; default QREG_CODE): clones, runs/, benchmarks/,
#                scans/, logs/, secrets/, the site config and the optional qreg.env
#   QREG_CONFIG  the site config (default <root>/config.toml), merged over defaults.toml
QREG_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QR="${QR_ROOT:-$QREG_CODE}"
# shellcheck disable=SC1091
[ -f "$QR/qreg.env" ] && . "$QR/qreg.env"
QREG_CONFIG="${QREG_CONFIG:-$QR/config.toml}"
export QR_ROOT="$QR" QREG_CONFIG

# Print the canonical path of a regular file inside <root>/runs/ (symlinks resolved), else fail.
# The agent's posting wrappers send only such files, never secrets/ or other files on the host.
qreg_run_file() {
  local f runs
  f=$(realpath -e -- "$1" 2>/dev/null) && runs=$(realpath -e -- "$QR/runs" 2>/dev/null) || return 1
  case "$f" in "$runs"/*) [ -f "$f" ] && printf '%s\n' "$f" ;; *) return 1 ;; esac
}
