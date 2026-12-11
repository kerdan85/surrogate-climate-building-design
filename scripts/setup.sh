#!/usr/bin/env bash
# Downloads the two external dependencies into the repository root. Run from the root.
set -euo pipefail
EP=EnergyPlus-25.1.0-68a4a7c774-Linux-Ubuntu24.04-x86_64
ATLAS_COMMIT=ed29da33d38ae767d19caafd4cde06042cbe00f4
mkdir -p ep runs work/epw/base work/epw/future
if ! ls ep/EnergyPlus*/energyplus >/dev/null 2>&1; then
  curl -fL "https://github.com/NREL/EnergyPlus/releases/download/v25.1.0/$EP.tar.gz" | tar -xz -C ep
fi
if [ ! -d atlas ]; then
  git clone --filter=blob:none https://github.com/IPCC-WG1/atlas atlas
  git -C atlas checkout "$ATLAS_COMMIT"
fi
