#!/bin/bash
# Run the unit test suite inside the Quokka container (Python 3.12). Needs no GPU, git remote or
# deployment data; QREG_SIF / QREG_SINGULARITY / QREG_BIND as for scripts/qreg.
. "$(dirname "$0")/env.sh"
"${QREG_SINGULARITY:-singularity}" exec --bind "$QREG_CODE${QREG_BIND:+,$QREG_BIND}" \
  "${QREG_SIF:-$QR/quokka.sif}" bash -c "cd '$QREG_CODE' && python3 -m unittest discover -s tests -t . $*" 2>&1 \
  | grep -v '^INFO:'
exit "${PIPESTATUS[0]}"
