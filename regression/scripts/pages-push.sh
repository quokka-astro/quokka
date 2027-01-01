#!/bin/bash
# Commit and push the Pages clone. With an SSH remote the SSH key is used; with HTTPS the token is read from secrets/github.token via
# GIT_ASKPASS — never stored in the remote URL or printed.
set -uo pipefail
. "$(dirname "$0")/env.sh"
TOKEN_FILE="$QR/secrets/github.token"
# Pages clone = [pages] repo_dir in the site config (overridable with PAGES_DIR).
WEB="${PAGES_DIR:-$(sed -nE 's/^repo_dir *= *"([^"]+)".*/\1/p' "$QREG_CONFIG" 2>/dev/null | head -1)}"
WEB="${WEB:-$QR/web-new}"
[ -d "$WEB/.git" ] || { echo "pages: $WEB is not a git clone; skipping"; exit 0; }
cd "$WEB" || exit 3
# nightly.sh and scan.sh may push the same clone at once: one at a time.
exec 8>"$WEB/.git/qreg-push.lock"; flock -w 1800 8 || { echo "pages: push lock busy"; exit 3; }
git add -A . 2>/dev/null
git diff --cached --quiet && { echo "pages: nothing to commit"; exit 0; }
git -c user.name="Quokka CI Bot" -c user.email="quokka-ci-bot@quokka.dev" \
  commit -q --no-verify -m "Nightly regression ${1:-update}" || exit 3
ASK=$(mktemp); trap 'rm -f "$ASK"' EXIT
printf '#!/bin/sh\ncase "$1" in Username*) echo x-access-token;; *) cat "%s";; esac\n' "$TOKEN_FILE" > "$ASK"
chmod 700 "$ASK"
export GIT_ASKPASS="$ASK" GIT_TERMINAL_PROMPT=0
git -c core.hooksPath=/dev/null -c credential.helper= pull -q --rebase origin HEAD || { git rebase --abort 2>/dev/null; echo "pages: pull failed"; exit 3; }
git -c core.hooksPath=/dev/null -c credential.helper= push -q origin HEAD \
  && echo "pages: pushed" || { echo "pages: push failed"; exit 3; }
