#!/bin/bash
# Job-started hook for the quokka-review runner: refuse every job except the one
# in quokka-review.yml on the default branch.
#
# Workflow steps run on the host, as the runner's account. Anyone who can push a
# branch could write a workflow that asks for this runner's label, so the check
# has to be on the host, where a branch can't change it. Install a copy outside
# the runner's work directory (see README.md).
set -euo pipefail
allowed="quokka-astro/quokka/.github/workflows/quokka-review.yml@refs/heads/development"
if [ "${GITHUB_EVENT_NAME:-}" != issue_comment ] || [ "${GITHUB_WORKFLOW_REF:-}" != "$allowed" ]; then
	echo "::error::this runner only accepts $allowed on issue_comment, not ${GITHUB_WORKFLOW_REF:-?} on ${GITHUB_EVENT_NAME:-?}"
	exit 1
fi
