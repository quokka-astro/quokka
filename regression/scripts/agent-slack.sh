#!/bin/bash
# Post a plain mrkdwn message to Slack. Usage: agent-slack.sh <message-file>
# The webhook URL is read from secrets/ and never printed.
set -euo pipefail
. "$(dirname "$0")/env.sh"
HOOK="$QR/secrets/slack.webhook"
MSG=$(qreg_run_file "${1:-}") || { echo "usage: $0 <message-file under $QR/runs/>"; exit 2; }
if [ ! -s "$HOOK" ]; then echo "Slack not configured; message NOT sent"; exit 0; fi
BODY=$(mktemp); trap 'rm -f "$BODY"' EXIT
python3 -c 'import json,sys; print(json.dumps({"text": open(sys.argv[1]).read()}))' "$MSG" > "$BODY"
# URL is passed via a curl config on stdin so it never appears in argv.
printf 'url = "%s"\n' "$(cat "$HOOK")" \
  | curl -sS -f -X POST -H 'Content-Type: application/json' --data-binary @"$BODY" --config - >/dev/null \
  && echo "Slack: posted"
