#!/usr/bin/env bash
# Run LOCALLY (Git Bash). Uploads scripts + preprocessed tensors. NO photos, NO models.
# Usage: POD_HOST=<ip> POD_PORT=<port> [POD_KEY=~/.ssh/id_ed25519] bash pod/push_to_pod.sh
set -euo pipefail
: "${POD_HOST:?}" "${POD_PORT:?}"
K=${POD_KEY:+-i $POD_KEY}
SSH="ssh -p $POD_PORT $K -o StrictHostKeyChecking=accept-new"
cd "$(dirname "$0")/.."
$SSH root@$POD_HOST "mkdir -p /workspace/ram-batch/{src,pod,data,models,results}"
tar cf - src/*.py pod/*.sh requirements-export.txt CLAUDE.md data/ram_tag_list.txt data/ram_tag_list_threshold.txt \
    data/photo_order.json | $SSH root@$POD_HOST "tar xf - -C /workspace/ram-batch"
# the big ones, resumable
rsync -avP -e "ssh -p $POD_PORT $K" data/inputs.npy data/logits_today_dml.npy data/logits_today_cpu.npy \
    data/tags_today_dml.json data/tags_today_cpu.json root@$POD_HOST:/workspace/ram-batch/data/
