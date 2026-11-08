#!/usr/bin/env bash
# Shared settings for the scripts in this folder. Source it; do not run it directly.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OMNI_DATA_HOME="${OMNI_DATA_HOME:-$REPO_ROOT/omni-depth-full}"
MAX_TRANSFER_GB="${MAX_TRANSFER_GB:-100}"   # per fetch command
MAX_STORAGE_GB="${MAX_STORAGE_GB:-250}"     # total data-root cap, not a reservation
RESERVE_GB="${RESERVE_GB:-10}"              # keep this much filesystem space free
DRY_RUN="${DRY_RUN:-0}"                     # 1: append --dry-run to every omni call

# Run an omni command. With DRY_RUN=1, adds --dry-run (offline estimate, no writes).
omni_run() {
    local extra=()
    if [[ "$DRY_RUN" == 1 ]]; then
        extra+=(--dry-run)
    fi
    echo "+ omni $*"
    omni "$@" ${extra[@]+"${extra[@]}"}
}
