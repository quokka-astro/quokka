#!/bin/bash
# Review one pull request in a Singularity container (host side). Run by
# quokka-review.yml on the self-hosted runner, from a checkout of the default
# branch. in_container.sh does the work inside.
#
# The container builds and runs the pull request's code, so nothing it writes is
# trusted: it sees none of the host's files except this checkout (read-only), its
# scratch directory is never used by git on the host, and only plain files that
# don't contain the Claude token are copied out.
#
# From the workflow: REPO PR HEAD_SHA BASE_REF COMMENT_BODY GH_TOKEN OUT
# From the runner's .env file (see README.md):
#   QUOKKA_REVIEW_IMAGE       Singularity image with Claude and the CUDA toolchain
#   QUOKKA_REVIEW_TOKEN_FILE  file holding the token from `claude setup-token`
#   QUOKKA_REVIEW_SCRATCH     where to build; a local disk (default /tmp)
#   QUOKKA_REVIEW_TIMEOUT     limit on Claude's run (default 170m)
#   QUOKKA_REVIEW_USERNS      1 or 0 to force --userns on or off (default: detect)
#   SINGULARITY_BIN           singularity, if not on PATH
set -euo pipefail

: "${REPO:?}" "${PR:?}" "${HEAD_SHA:?}" "${BASE_REF:?}" "${COMMENT_BODY:?}" "${GH_TOKEN:?}" "${OUT:?}"
: "${QUOKKA_REVIEW_IMAGE:?set it in the runner .env file}" "${QUOKKA_REVIEW_TOKEN_FILE:?set it in the runner .env file}"
[[ $PR =~ ^[0-9]+$ ]] || { echo "bad pull request number: $PR" >&2; exit 2; }
[[ $HEAD_SHA =~ ^[0-9a-f]{40}$ ]] || { echo "bad commit: $HEAD_SHA" >&2; exit 2; }
[ -r "$QUOKKA_REVIEW_IMAGE" ] || { echo "no image at $QUOKKA_REVIEW_IMAGE" >&2; exit 2; }

SING=${SINGULARITY_BIN:-singularity}
command -v "$SING" >/dev/null || { echo "singularity not found; set SINGULARITY_BIN" >&2; exit 2; }
TRUSTED=$(cd "$(dirname "$0")/../../.." && pwd -P)

claude_token=$(tr -d '[:space:]' < "$QUOKKA_REVIEW_TOKEN_FILE")
[ -n "$claude_token" ] || { echo "$QUOKKA_REVIEW_TOKEN_FILE is empty" >&2; exit 2; }
echo "::add-mask::$claude_token"

work=$(mktemp -d "${QUOKKA_REVIEW_SCRATCH:-/tmp}/quokka-review-pr$PR.XXXXXX")
pid=
cleanup() {
	if [ -n "$pid" ]; then
		kill -TERM "$pid" 2>/dev/null || true
		wait "$pid" 2>/dev/null || true
	fi
	rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 143' INT TERM
mkdir "$work/home" "$work/tmp" "$work/workspace" "$work/out" "$work/singularity"
rm -rf "$OUT" && mkdir -p "$OUT"

args=(--containall --home "$work/home:/home/reviewer" --bind "$work/tmp:/tmp"
	--bind "$work/workspace:/workspace" --bind "$work/out:/out" --bind "$TRUSTED:/trusted:ro" --pwd /workspace)
[ ! -e /dev/nvidiactl ] || args+=(--nv)
# Without squashfs in the kernel (magpie), the image needs a user namespace and
# squashfuse. Elsewhere (avatargpu), --nv refuses --userns.
case ${QUOKKA_REVIEW_USERNS:-auto} in
	1) args+=(--userns) ;;
	0) ;;
	*) grep -qw squashfs /proc/filesystems || modinfo squashfs >/dev/null 2>&1 || args+=(--userns) ;;
esac

# squashfuse can't unmount on NFS, so its mount point is on the scratch disk too.
export SINGULARITY_TMPDIR=$work/singularity
# In the environment rather than --env, which would show the tokens in `ps`.
export SINGULARITYENV_CLAUDE_CODE_OAUTH_TOKEN=$claude_token SINGULARITYENV_GH_TOKEN=$GH_TOKEN
export SINGULARITYENV_REPO=$REPO SINGULARITYENV_PR=$PR SINGULARITYENV_HEAD_SHA=$HEAD_SHA SINGULARITYENV_BASE_REF=$BASE_REF
export SINGULARITYENV_REVIEW_TIMEOUT=${QUOKKA_REVIEW_TIMEOUT:-170m}
printf '%s\n' "${COMMENT_BODY#/quokka-review}" > "$work/out/instruction.txt"

echo "== reviewing $REPO#$PR at $HEAD_SHA on $(hostname -s)"
# In the background, so that the traps run as soon as a signal arrives.
"$SING" exec "${args[@]}" "$QUOKKA_REVIEW_IMAGE" bash /trusted/.github/workflows/quokka-review/in_container.sh </dev/null &
pid=$!
status=0
wait "$pid" || status=$?
pid=

for f in COMMENT.md REVIEW.md agent.log; do
	src=$work/out/$f
	# A symlink could point at any file this account can read.
	if [ -L "$src" ] || [ ! -f "$src" ]; then
		continue
	fi
	if grep -qF -f <(printf '%s\n' "$claude_token") "$src"; then
		echo "::error::$f contains the Claude token, so it was dropped"
		status=1
		continue
	fi
	cp "$src" "$OUT/$f"
done
[ "$status" -eq 0 ] || { echo "review failed (exit $status)" >&2; exit "$status"; }
[ -s "$OUT/COMMENT.md" ] || { echo "the review wrote no COMMENT.md; see agent.log in the artifact" >&2; exit 1; }
