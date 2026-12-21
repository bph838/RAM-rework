#!/usr/bin/env bash
# Run LOCALLY (Git Bash). Uploads SCRIPTS ONLY over SSH. Tensors, reference outputs and tag lists come from the
# private S3 bucket: on the pod run  bash pod/pull_from_s3.sh  (see that file). NO photos, NO models here.
# Usage: POD_HOST=<ip> POD_PORT=<port> [POD_KEY=~/.ssh/id_ed25519] bash pod/push_to_pod.sh
set -euo pipefail
: "${POD_HOST:?}" "${POD_PORT:?}"
K=${POD_KEY:+-i $POD_KEY}
SSH="ssh -p $POD_PORT $K -o StrictHostKeyChecking=accept-new"
cd "$(dirname "$0")/.."
$SSH root@$POD_HOST "mkdir -p /workspace/ram-batch/{src,pod,data,models,results}"
tar cf - src/*.py pod/*.sh requirements-export.txt CLAUDE.md | $SSH root@$POD_HOST "tar xf - -C /workspace/ram-batch"
