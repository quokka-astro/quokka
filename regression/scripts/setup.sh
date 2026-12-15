#!/bin/bash
# One-time setup of a qreg deployment root (QR_ROOT). Safe to re-run. Run it from the Quokka
# clone that holds this code (not from <root>/quokka, the test clone qreg checks out per commit).
set -euo pipefail
. "$(dirname "$0")/env.sh"
mkdir -p "$QR"
cd "$QR"
[ -d quokka ] || git clone --recursive -b development https://github.com/quokka-astro/quokka.git quokka
[ -d amrex ] || git clone -b development https://github.com/AMReX-Codes/amrex.git amrex  # fcompare (built on first run)
mkdir -p logs
[ -f config.toml ] || { cp "$QREG_CODE/config.example.toml" config.toml; echo "NOTE: edit $QR/config.toml"; }
[ -f qreg.env ] || cp "$QREG_CODE/qreg.env.example" qreg.env
[ -e "${QREG_SIF:-quokka.sif}" ] || echo "NOTE: put the container image at $QR/quokka.sif or set QREG_SIF in $QR/qreg.env"

# Secrets (never committed, never in remote URLs, never read by the agent).
mkdir -p secrets && chmod 700 secrets
for f in github.token slack.webhook; do
  [ -f "secrets/$f" ] || { : > "secrets/$f"; chmod 600 "secrets/$f"; echo "NOTE: fill in $QR/secrets/$f"; }
done

# Pages clone over SSH (pushes use the SSH key; no token in the URL).
[ -d web-new/.git ] || git clone git@github.com:quokka-astro/regression-testing-results-new.git web-new
echo "setup done"
