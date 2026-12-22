#!/bin/bash
# GitHub issues for the regression agent. The token is read from secrets/ and never printed.
#   agent-issue.sh search "<words>"             -> open issues matching, one per line: number<TAB>title<TAB>url
#   agent-issue.sh create "<title>" <body-file> -> prints the new issue URL
#   agent-issue.sh comment <number> <body-file> -> prints the comment URL
set -euo pipefail
. "$(dirname "$0")/env.sh"
REPO=$(sed -n 's/^repo *= *"\(.*\)"/\1/p' "$QREG_CONFIG" "$QREG_CODE/defaults.toml" 2>/dev/null | head -1)
TOKEN_FILE="$QR/secrets/github.token"
[ -s "$TOKEN_FILE" ] || { echo "GitHub token not configured"; exit 2; }
# Headers come from a process-substitution file so the token never appears in argv (/proc/*/cmdline).
api() { curl -sS -f -H @<(printf 'Authorization: Bearer %s\nAccept: application/vnd.github+json\n' "$(cat "$TOKEN_FILE")") "$@"; }
body_json() { python3 -c 'import json,sys; d={"body": open(sys.argv[1]).read()}; t=sys.argv[2:]; d.update({"title": t[0]} if t else {}); print(json.dumps(d))' "$@"; }
case "${1:-}" in
  search)
    q=$(python3 -c 'import urllib.parse,sys; print(urllib.parse.quote(sys.argv[1]))' "repo:$REPO is:issue is:open $2")
    api "https://api.github.com/search/issues?q=$q&per_page=10" \
      | python3 -c 'import json,sys; [print("\t".join(str(i[k]) for k in ("number","title","html_url"))) for i in json.load(sys.stdin)["items"]]' ;;
  create)
    body=$(qreg_run_file "${3:-}") || { echo "body file must be under $QR/runs/"; exit 2; }
    body_json "$body" "$2" | api -X POST "https://api.github.com/repos/$REPO/issues" --data-binary @- \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["html_url"])' ;;
  comment)
    body=$(qreg_run_file "${3:-}") || { echo "body file must be under $QR/runs/"; exit 2; }
    body_json "$body" | api -X POST "https://api.github.com/repos/$REPO/issues/$2/comments" --data-binary @- \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["html_url"])' ;;
  *) sed -n '2,6p' "$0"; exit 2 ;;
esac
