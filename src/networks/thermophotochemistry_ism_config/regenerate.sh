#!/usr/bin/env bash
# Regenerates the two ISM networks (their network.hpp) from this directory's thermophotochemistry_ism.jet:
# thermophotochemistry_ism (atomic gas) from jaffgen.toml, and thermophotochemistry_ism_molecular (with H2 and CO) from
# jaffgen_molecular.toml. Both read ism_common.jfunc, then their own ism_atomic.jfunc or ism_atomic_and_molecular.jfunc. By default, clones jaff at the
# pinned commit into a temp dir and runs jaffgen there. Pass --jaff-path to
# use an existing local jaff checkout instead, bypassing the clone.
#
# It uses jaff's quokka template, which writes network.hpp (and a copy of the template's default jaffgen.toml).
# TODO: JAFF_COMMIT is the head of jaff's branch feature/quokka-ism-template, which adds state variables and
# an optional analytic Jacobian to the quokka template of jaff-chemistry/jaff#228. Pin it to jaff's main once both are merged.
set -euo pipefail

usage() {
	echo "Usage: $0 [--jaff-path <path-to-jaff-checkout>]" >&2
	exit 1
}

JAFF_PATH=""
while [[ $# -gt 0 ]]; do
	case "$1" in
	--jaff-path)
		[[ $# -ge 2 ]] || usage
		JAFF_PATH="$2"
		shift 2
		;;
	*)
		usage
		;;
	esac
done

JAFF_REPO="https://github.com/jaff-chemistry/jaff.git"
JAFF_COMMIT="835e4322ee7b52e8e6834dce2d05496f336d50ea"
# Pin sympy version so that jaffgen's output is reproducible
SYMPY_VERSION="1.14.0"

CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NETWORKS_DIR="$(cd "${CONFIG_DIR}/.." && pwd)"

# Check every tool before the first output is written, so that a missing one cannot leave one network regenerated and the other not
if ! command -v clang-format >/dev/null 2>&1; then
	echo "error: clang-format is not on PATH; it formats the generated network.hpp" >&2
	exit 1
fi

TMPDIR="$(mktemp -d)"
trap 'rm -rf "${TMPDIR}"' EXIT

if [[ -n "${JAFF_PATH}" ]]; then
	if [[ ! -d "${JAFF_PATH}" ]]; then
		echo "error: --jaff-path '${JAFF_PATH}' does not exist or is not a directory" >&2
		exit 1
	fi
	JAFF_DIR="$(cd "${JAFF_PATH}" && pwd)"
	echo "==> Using existing jaff checkout at ${JAFF_DIR}"
else
	echo "==> Cloning ${JAFF_REPO} into ${TMPDIR}/jaff"
	git clone "${JAFF_REPO}" "${TMPDIR}/jaff"
	echo "==> Checking out commit ${JAFF_COMMIT}"
	if ! git -C "${TMPDIR}/jaff" checkout "${JAFF_COMMIT}"; then
		echo "error: commit '${JAFF_COMMIT}' not found in ${JAFF_REPO}" >&2
		exit 1
	fi
	JAFF_DIR="${TMPDIR}/jaff"
fi

echo "==> Creating venv at ${TMPDIR}/venv"
python3 -m venv "${TMPDIR}/venv"
echo "==> Installing jaff from ${JAFF_DIR}"
"${TMPDIR}/venv/bin/pip" install --quiet -e "${JAFF_DIR}"
echo "==> Pinning sympy==${SYMPY_VERSION}"
"${TMPDIR}/venv/bin/pip" install --quiet "sympy==${SYMPY_VERSION}"

# generate <config> <output folder>
generate() {
	local outdir="${NETWORKS_DIR}/$2"
	echo "==> Running jaffgen with $1, output to ${outdir}"
	"${TMPDIR}/venv/bin/jaffgen" \
		--config "${CONFIG_DIR}/$1" \
		--network "${CONFIG_DIR}/thermophotochemistry_ism.jet" \
		--template quokka \
		--outdir "${outdir}"
	echo "==> Running clang-format on ${outdir}/network.hpp"
	clang-format -i --style="file:${NETWORKS_DIR}/../.clang-format" "${outdir}/network.hpp"
}

generate jaffgen.toml thermophotochemistry_ism
generate jaffgen_molecular.toml thermophotochemistry_ism_molecular
# jaffgen also writes the quokka template's default jaffgen.toml; in the molecular folder it is not overwritten by the
# config (named jaffgen_molecular.toml there) and is not used
rm -f "${NETWORKS_DIR}/thermophotochemistry_ism_molecular/jaffgen.toml"

echo "==> Done"
