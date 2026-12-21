#!/usr/bin/env bash
# Run LOCALLY (Git Bash). Sends scripts plus the SMALL reference files (tag lists, today's logits/tags, ~8 MB) over SSH.
# The photos are NOT sent: on the pod run  bash pod/pull_from_s3.sh  to fetch them from the private bucket and rebuild
# data/inputs.npy. NO photos, NO models, NO inputs.npy here.
# Usage: POD_HOST=<ip> POD_PORT=<port> [POD_KEY=~/.ssh/id_ed25519] bash pod/push_to_pod.sh
set -euo pipefail
: "${POD_HOST:?}" "${POD_PORT:?}"
K=${POD_KEY:+-i $POD_KEY}
SSH="ssh -p $POD_PORT $K -o StrictHostKeyChecking=accept-new"
cd "$(dirname "$0")/.."
$SSH root@$POD_HOST "mkdir -p /workspace/ram-batch/{src,pod,data,models,results}"
tar cf - src/*.py pod/*.sh requirements-export.txt CLAUDE.md | $SSH root@$POD_HOST "tar xof - -C /workspace/ram-batch"
tar cf - data/ram_tag_list.txt data/ram_tag_list_threshold.txt data/logits_today_dml.npy data/logits_today_cpu.npy \
    data/tags_today_dml.json data/tags_today_cpu.json | $SSH root@$POD_HOST "tar xof - -C /workspace/ram-batch"
