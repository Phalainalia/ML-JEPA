#!/usr/bin/env bash
# Clone prh-proof at the exact commit used for every run. Never edit the clone.
set -euo pipefail
PRH_COMMIT="16889149129d00181540ac566a5eb5ac250d33a4"   # on the server: git -C <path>/prh-proof rev-parse HEAD
[ -d prh-proof ] || git clone https://github.com/galilai-group/prh-proof prh-proof
git -C prh-proof checkout "$PRH_COMMIT"
echo "prh-proof at $(git -C prh-proof rev-parse --short HEAD)"
