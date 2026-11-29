#!/usr/bin/env bash
# Run one job on a Runpod pod, verify the Hugging Face upload, then release the pod.
#
# Usage:
#   bash scripts/runpod-job.sh bash scripts/download_depth_full.sh
#   bash scripts/runpod-job.sh --upload-only
#   bash scripts/runpod-job.sh --upload-only --package
#   bash scripts/runpod-job.sh --stop -- bash -c 'omni data prepare depth ...'
#
# The pod is released only when the job exits 0 AND the upload verifies complete.
# On failure the pod stays up so the log and the data root can be inspected.
#
# Environment:
#   OMNI_DATA_HOME    Data root; also the default verification root.
#   HF_TOKEN          Write-scoped token used by the job and the verifier.
#   HF_REPO_ID        Target dataset repo, e.g. you/omni-depth-coco.
#   HF_PRIVATE=1      Create the repo private in --upload-only mode (default: public).
#   VERIFY=strict     (default) Require a verified upload before releasing.
#   VERIFY=none       Release after a successful job without checking Hugging Face.
#   VERIFY_NAME       Dataset name to verify (default: $DATASET or coco-depth-full).
#   VERIFY_REPO_ID    Repo to verify (default: $HF_REPO_ID).
#   VERIFY_ROOT       Data root to verify (default: $OMNI_DATA_HOME).
#   VERIFY_LAYOUT     auto (default), labels, dataset or shards.
#   VERIFY_ATTEMPTS   Repository listings before failing (default: 30).
#   VERIFY_DELAY      Seconds between listings (default: 10).
#   PACK_DIR          Shard pack directory (default: $VERIFY_ROOT/exports/$VERIFY_NAME).
#   SHARD_GB          Target size of one tar shard for --package (default: 2).
#   SELF_TERMINATE=1  (default) Release this pod after a verified success.
#   POD_ACTION=remove (default) or stop; none leaves the pod alone.
#   JOB_NAME          Log and marker name (default: job-<UTC timestamp>).
#   JOB_LOG_DIR       Log directory (default: /workspace/logs).
#   RUNPODCTL         runpodctl binary (default: runpodctl).
#   DRY_RUN=1         Rehearse: never verify or release.
#
# Run it under tmux or nohup so an SSH disconnect cannot kill the job.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
set -Eeuo pipefail

SELF_TERMINATE="${SELF_TERMINATE:-1}"
POD_ACTION="${POD_ACTION:-remove}"
VERIFY="${VERIFY:-strict}"
VERIFY_NAME="${VERIFY_NAME:-${DATASET:-coco-depth-full}}"
VERIFY_REPO_ID="${VERIFY_REPO_ID:-${HF_REPO_ID:-}}"
VERIFY_ROOT="${VERIFY_ROOT:-${OMNI_DATA_HOME:-}}"
VERIFY_LAYOUT="${VERIFY_LAYOUT:-auto}"
VERIFY_ATTEMPTS="${VERIFY_ATTEMPTS:-30}"
VERIFY_DELAY="${VERIFY_DELAY:-10}"
PACK_DIR="${PACK_DIR:-}"
SHARD_GB="${SHARD_GB:-2}"
JOB_LOG_DIR="${JOB_LOG_DIR:-/workspace/logs}"
RUNPODCTL="${RUNPODCTL:-runpodctl}"
UPLOAD_ONLY=0
PACKAGE=0
SKIP_UPLOAD=0
if [[ -z "$PACK_DIR" && -n "$VERIFY_ROOT" ]]; then
    PACK_DIR="$VERIFY_ROOT/exports/$VERIFY_NAME"
fi

die() {
    echo "error: $*" >&2
    exit 2
}

usage() {
    sed -n '2,/^# Run it under/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
}

# Resolve the upload layout for --upload-only when set to auto.
# A copy dataset defaults to the shard pack; a symlink dataset uploads labels.
resolve_layout() {
    python3 - "$VERIFY_ROOT" "$VERIFY_NAME" <<'PY'
import json
import sys
from pathlib import Path

root, name = sys.argv[1], sys.argv[2]
pack = Path(root) / "exports" / name
if (pack / "manifest.json").is_file():
    print("shards")
    raise SystemExit(0)
document = Path(root) / "datasets" / "depth" / name / "dataset.json"
try:
    metadata = json.loads(document.read_text())
except (OSError, ValueError) as error:
    raise SystemExit(f"Cannot read {document}: {error}") from error
print("shards" if metadata.get("storage") == "copy" else "labels")
PY
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name)
            [[ $# -ge 2 ]] || die "--name needs a value"
            JOB_NAME="$2"
            shift 2
            ;;
        --upload-only) UPLOAD_ONLY=1; shift ;;
        --package) PACKAGE=1; shift ;;
        --no-terminate) SELF_TERMINATE=0; shift ;;
        --stop) POD_ACTION=stop; shift ;;
        -h | --help) usage; exit 0 ;;
        --) shift; break ;;
        -*) die "unknown option: $1 (use -- before a command that starts with '-')" ;;
        *) break ;;
    esac
done

JOB_NAME="${JOB_NAME:-job-$(date -u +%Y%m%dT%H%M%SZ)}"

# Logs stay on the network volume so they survive pod removal.
if ! mkdir -p "$JOB_LOG_DIR" 2>/dev/null || [[ ! -w "$JOB_LOG_DIR" ]]; then
    JOB_LOG_DIR="${PWD}/.runpod-logs"
    mkdir -p "$JOB_LOG_DIR"
fi
LOG="$JOB_LOG_DIR/$JOB_NAME.log"
MARKER="$JOB_LOG_DIR/$JOB_NAME.complete"
exec > >(tee -a "$LOG") 2>&1

preflight() {
    case "$POD_ACTION" in
        remove | stop | none) ;;
        *) die "POD_ACTION must be remove, stop or none, not $POD_ACTION." ;;
    esac
    case "$VERIFY" in
        strict | none) ;;
        *) die "VERIFY must be strict or none, not $VERIFY." ;;
    esac
    if [[ "$UPLOAD_ONLY" == 1 ]]; then
        [[ -n "$VERIFY_ROOT" ]] || die "Set OMNI_DATA_HOME (or VERIFY_ROOT) for --upload-only."
        [[ -n "$VERIFY_REPO_ID" ]] || die "Set HF_REPO_ID (or VERIFY_REPO_ID) for --upload-only."
        [[ -n "${HF_TOKEN:-}" ]] || die "Set HF_TOKEN to a write-scoped Hugging Face token."
        # --package always publishes the shard pack; the packer resolves a
        # symlink dataset too, so no storage mode is required.
        if [[ "$PACKAGE" == 1 ]]; then
            VERIFY_LAYOUT="shards"
        elif [[ "$VERIFY_LAYOUT" == "auto" ]]; then
            if [[ -f "$PACK_DIR/manifest.json" ]]; then
                VERIFY_LAYOUT="shards"
            else
                VERIFY_LAYOUT="$(resolve_layout)"
            fi
        fi
    fi
    if [[ "$PACKAGE" == 1 && "$UPLOAD_ONLY" != 1 ]]; then
        die "--package is only valid with --upload-only."
    fi
    if [[ "$VERIFY" != "none" ]]; then
        [[ -n "$VERIFY_REPO_ID" ]] || die "Set HF_REPO_ID (or VERIFY_REPO_ID), or pass VERIFY=none."
        [[ -n "${HF_TOKEN:-}" ]] || die "Set HF_TOKEN, or pass VERIFY=none."
        [[ -n "$VERIFY_ROOT" ]] || die "Set OMNI_DATA_HOME (or VERIFY_ROOT) so the upload can be verified."
        [[ -d "$VERIFY_ROOT" ]] || die "Data root does not exist: $VERIFY_ROOT"
    fi
    if [[ "$SELF_TERMINATE" == 1 && "$POD_ACTION" != "none" && "$DRY_RUN" != 1 ]]; then
        [[ -n "${RUNPOD_POD_ID:-}" ]] || die "RUNPOD_POD_ID is not set; pass --no-terminate when running outside a pod."
        [[ -n "${RUNPOD_API_KEY:-}" ]] || die "Set RUNPOD_API_KEY, or pass --no-terminate."
        command -v "$RUNPODCTL" >/dev/null 2>&1 || die "$RUNPODCTL not found; install it or set RUNPODCTL."
    fi
}

write_marker() {
    local status="verified"
    if [[ "$VERIFY" == "none" ]]; then
        status="unverified"
    fi
    {
        echo "job=$JOB_NAME"
        echo "status=$status"
        echo "pod=${RUNPOD_POD_ID:-}"
        echo "repo=$VERIFY_REPO_ID"
        echo "dataset=$VERIFY_NAME"
        echo "layout=$VERIFY_LAYOUT"
        echo "log=$LOG"
        echo "finished=$(date -u +%FT%TZ)"
    } >"$MARKER"
    echo "Wrote $MARKER"
}

verify_upload() {
    local args=(
        --root "$VERIFY_ROOT" --name "$VERIFY_NAME" --repo-id "$VERIFY_REPO_ID"
        --layout "$VERIFY_LAYOUT" --pack-dir "$PACK_DIR"
        --attempts "$VERIFY_ATTEMPTS" --delay "$VERIFY_DELAY"
    )
    echo "+ python3 scripts/verify_depth_upload.py ${args[*]}"
    python3 "$REPO_ROOT/scripts/verify_depth_upload.py" "${args[@]}"
}

release_pod() {
    local pod="${RUNPOD_POD_ID:-}"
    if [[ "$SELF_TERMINATE" != 1 ]]; then
        echo "SELF_TERMINATE=0: leaving pod ${pod:-<none>} running."
        return 0
    fi
    if [[ "$POD_ACTION" == "none" ]]; then
        echo "POD_ACTION=none: leaving pod $pod running."
        return 0
    fi
    sync
    echo "+ $RUNPODCTL pod $POD_ACTION $pod"
    # A remove can cut this container's connection before the call returns.
    local rc=0
    "$RUNPODCTL" pod "$POD_ACTION" "$pod" || rc=$?
    if [[ "$rc" -ne 0 ]]; then
        echo "warning: $RUNPODCTL pod $POD_ACTION exited $rc; pod $pod may still be running." >&2
        return 1
    fi
    echo "Runpod $POD_ACTION requested for pod $pod."
    echo "The network volume survives; delete it after confirming the repo:"
    echo "  $RUNPODCTL network-volume list"
    echo "  $RUNPODCTL network-volume delete <volume-id>"
}

finish() {
    local status=$?
    trap - EXIT INT TERM
    set +e
    echo
    echo "=== $JOB_NAME finished with status $status at $(date -u +%FT%TZ) ==="
    if [[ "$status" -ne 0 ]]; then
        echo "Job failed; leaving pod ${RUNPOD_POD_ID:-<none>} running for inspection."
        echo "Log: $LOG"
        exit "$status"
    fi
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "DRY_RUN=1: skipping verification and pod release."
        exit 0
    fi
    if [[ "$VERIFY" != "none" ]]; then
        if ! verify_upload; then
            echo "Upload not verified: the pod is left running. Rerun the upload or inspect $LOG."
            exit 1
        fi
    else
        echo "VERIFY=none: releasing without checking Hugging Face."
    fi
    write_marker
    if ! release_pod; then
        echo "Job and upload succeeded, but the pod was not released; release it manually." >&2
        exit 1
    fi
    exit 0
}
trap finish EXIT
trap 'exit 130' INT TERM

preflight

if [[ "$UPLOAD_ONLY" == 1 ]]; then
    if [[ "$PACKAGE" == 1 ]]; then
        if [[ -f "$PACK_DIR/manifest.json" ]]; then
            echo "Reusing shard pack: $PACK_DIR"
        else
            PACK_ARGS=(--root "$VERIFY_ROOT" --name "$VERIFY_NAME" --repo-id "$VERIFY_REPO_ID"
                --output "$PACK_DIR" --shard-gb "$SHARD_GB")
            if [[ "$DRY_RUN" == 1 ]]; then
                PACK_ARGS+=(--dry-run)
            fi
            echo "+ python3 scripts/pack_depth_dataset.py ${PACK_ARGS[*]}"
            python3 "$REPO_ROOT/scripts/pack_depth_dataset.py" "${PACK_ARGS[@]}"
            if [[ "$DRY_RUN" == 1 && ! -f "$PACK_DIR/manifest.json" ]]; then
                echo "Dry run: shard pack was not written; skipping the upload plan."
                SKIP_UPLOAD=1
            fi
        fi
    fi
    if [[ "$SKIP_UPLOAD" == 1 ]]; then
        CMD=(true)
    else
        CMD=(
            python3 "$REPO_ROOT/scripts/upload_depth_labels.py"
            --root "$VERIFY_ROOT" --name "$VERIFY_NAME"
            --repo-id "$VERIFY_REPO_ID" --layout "$VERIFY_LAYOUT"
        )
        if [[ "$VERIFY_LAYOUT" == "shards" ]]; then
            CMD+=(--pack-dir "$PACK_DIR")
        fi
        if [[ "${HF_PRIVATE:-0}" == 1 ]]; then
            CMD+=(--private)
        fi
        if [[ "$DRY_RUN" == 1 ]]; then
            CMD+=(--dry-run)
        fi
    fi
else
    [[ $# -gt 0 ]] || die "No command given. Pass one after the options, or use --upload-only."
    CMD=("$@")
fi

echo "Job:     $JOB_NAME"
echo "Pod:     ${RUNPOD_POD_ID:-<not a pod>}"
echo "Data:    ${VERIFY_ROOT:-<unset>}"
echo "Verify:  $VERIFY ${VERIFY_REPO_ID:-(no repo)}"
echo "Release: $([[ "$SELF_TERMINATE" == 1 ]] && echo "$POD_ACTION" || echo "disabled")"
echo "Log:     $LOG"
echo "+ ${CMD[*]}"

set +e
"${CMD[@]}"
status=$?
set -e
exit "$status"
