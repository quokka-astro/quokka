#!/bin/bash
# Reproducibility scan of a commit range, then publish it on the dashboard. Runs on the host.
#   scripts/scan.sh A B [--tests ...] [--rel-tol X] [--slack]
# A is the OLDER end, B the newer (PR numbers or git revisions). A is the baseline; the
# candidates are the first-parent commits after it, up to and including B. A reversed range is
# refused (exit 3) before anything is built.
# qreg scan writes scans/<a7>-<b7>/report.json after every stage (status "running") and once
# more at the end. While it runs, a watcher re-renders the site and pushes it whenever a report
# changed (checked every QREG_PROGRESS_POLL s, default 60), so a long scan can be followed on
# the dashboard. Exit codes as qreg scan: 0 none, 1 breaks, 3 infrastructure or bad range.
set -uo pipefail
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPTS/env.sh"                       # QR (= QR_ROOT), QREG_CODE, QREG_CONFIG, <root>/qreg.env
QREG="${QREG:-$SCRIPTS/qreg}"
PAGES_PUSH="${PAGES_PUSH:-$SCRIPTS/pages-push.sh}"
POLL="${QREG_PROGRESS_POLL:-60}"
label="scan ${1:-}..${2:-}"

stamp=$(mktemp)
watch() {
  while sleep "$POLL"; do
    if [ -n "$(find "$QR/scans" -name report.json -newer "$stamp" 2>/dev/null | head -1)" ]; then
      touch "$stamp"                       # before rendering: a change during the push is caught next time
      "$QREG" report >/dev/null 2>&1 && "$PAGES_PUSH" "$label progress" >/dev/null 2>&1
    fi
  done
}
watch &
watcher=$!
stop_watch() { pkill -P "$watcher" 2>/dev/null; kill "$watcher" 2>/dev/null; wait "$watcher" 2>/dev/null; }
trap 'stop_watch; rm -f "$stamp"' EXIT

"$QREG" scan "$@"
rc=$?
stop_watch                                 # also kills its sleep, so the end is not delayed
[ $rc -ge 3 ] && exit $rc
"$PAGES_PUSH" "$label" || exit 3
exit $rc
