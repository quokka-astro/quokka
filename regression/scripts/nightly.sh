#!/bin/bash
# Nightly Quokka regression (cron entry point). Runs on the host, from a Quokka clone used only
# for this code; the data live in the deployment root QR_ROOT (see AGENTS.md):
#   00 04 * * * QR_ROOT=/path/to/qreg-deployment /path/to/quokka-qreg/regression/scripts/nightly.sh
# Prints to stdout (=> cron mail) only on infrastructure failure (exit 3).
# Exit: 0 all green/yellow/new, 1 any red, 2 any black, 3 infrastructure (incl. Slack/Pages failure).
set -uo pipefail
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPTS/env.sh"                       # QR (= QR_ROOT), QREG_CODE, QREG_CONFIG, <root>/qreg.env
QREG="${QREG:-$SCRIPTS/qreg}"
PAGES_PUSH="${PAGES_PUSH:-$SCRIPTS/pages-push.sh}"
CLAUDE="${CLAUDE:-claude}"
export PATH="$HOME/.local/bin:$PATH"     # claude; singularity via qreg.env (QREG_SINGULARITY) or PATH
mkdir -p "$QR/logs"
LOG="$QR/logs/nightly-$(date +%Y%m%d_%H%M%S).log"
NO_PUBLISH=0; NO_AGENT=0; EXTRA=()
for a in "$@"; do
  case "$a" in
    --no-publish) NO_PUBLISH=1 ;;
    --no-agent) NO_AGENT=1 ;;
    *) EXTRA+=("$a") ;;
  esac
done

run_agent() {
  local run_dir="$1" dry=""
  [ $NO_PUBLISH -eq 1 ] && dry=" DRY RUN: do not post to Slack or open issues; only write agent.md."
  # Absolute-path permission rules use a leading // in Claude Code. The agent starts in the code
  # directory (where its skill lives) and gets the deployment root as an extra directory. The skill
  # calls the helpers as scripts/agent-*.sh (relative to that directory): allow that form and the
  # absolute one, since Bash rules match the command as written.
  ( cd "$QREG_CODE" && timeout 30m "$CLAUDE" -p \
      "Use the quokka-regression skill to investigate the failed nightly run in $run_dir and report it. The deployment root (QR) is $QR. Run the helpers as scripts/agent-git.sh, scripts/agent-slack.sh and scripts/agent-issue.sh from $QREG_CODE.$dry" \
      --add-dir "$QR" \
      --allowedTools "Read" "Grep" "Glob" "Write(/${run_dir}/**)" \
        "Bash(scripts/agent-git.sh:*)" "Bash(scripts/agent-slack.sh:*)" "Bash(scripts/agent-issue.sh:*)" \
        "Bash($SCRIPTS/agent-git.sh:*)" "Bash($SCRIPTS/agent-slack.sh:*)" "Bash($SCRIPTS/agent-issue.sh:*)" \
      --disallowedTools "Read(/$QR/secrets/**)" "Grep(/$QR/secrets/**)" "Glob(/$QR/secrets/**)" \
      > "$run_dir/agent.log" 2>&1 )
  local arc=$?
  if [ $arc -ne 0 ] || [ ! -s "$run_dir/agent.md" ]; then
    echo "agent failed or timed out (rc=$arc, see $run_dir/agent.log)"
    printf 'Automated analysis unavailable (agent exit %s). See agent.log on the host.\n' "$arc" > "$run_dir/agent.md"
  fi
}

main() {
  exec 9>"$QR/.lock"
  if ! flock -w 14400 9; then echo "lock busy for 4h"; return 3; fi

  local out test_rc summary run_dir
  out=$("$QREG" nightly "${EXTRA[@]}" | tee /dev/stderr)
  test_rc=${PIPESTATUS[0]}
  [ $test_rc -ge 3 ] && return $test_rc
  summary=$(printf '%s\n' "$out" | sed -n 's/^SUMMARY=//p' | tail -1)
  [ -f "$summary" ] || { echo "no SUMMARY line from qreg nightly"; return 3; }
  run_dir=$(dirname "$summary")

  local pub_rc=0 run_id
  run_id=$(basename "$run_dir")
  [ $NO_PUBLISH -eq 0 ] && { "$PAGES_PUSH" "$run_id" || pub_rc=3; }   # results up before any bisection

  if [ $test_rc -eq 1 ] || [ $test_rc -eq 2 ]; then
    # Pin each newly failing test on the PR that broke it (only that test, only in between).
    # We hold .lock already: tell qreg not to take it again.
    QREG_LOCK_HELD=1 "$QREG" bisect "$run_id" || pub_rc=3
    "$QREG" report >/dev/null
    [ $NO_PUBLISH -eq 0 ] && { "$PAGES_PUSH" "$run_id bisection" || pub_rc=3; }
  fi
  [ $NO_PUBLISH -eq 0 ] && { "$QREG" deliver || pub_rc=3; }     # Slack, after bisection (names the PR)

  if [ $NO_AGENT -eq 0 ] && { [ $test_rc -eq 1 ] || [ $test_rc -eq 2 ]; } && command -v "$CLAUDE" >/dev/null; then
    run_agent "$run_dir"
    "$QREG" report >/dev/null
    [ $NO_PUBLISH -eq 0 ] && { "$PAGES_PUSH" "$(basename "$run_dir") agent analysis" || pub_rc=3; }
  fi
  [ $pub_rc -ne 0 ] && return $pub_rc
  return $test_rc
}

main "$@" >>"$LOG" 2>&1
rc=$?
if [ $rc -ge 3 ]; then
  echo "Quokka nightly regression: INFRASTRUCTURE FAILURE (code=$rc) at $(date) on $(hostname). Log: $LOG"
fi
exit $rc
