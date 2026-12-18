#!/usr/bin/env bash
# Run LOCALLY. Pulls only small result files (no models). Models travel via Hugging Face.
set -euo pipefail
: "${POD_HOST:?}" "${POD_PORT:?}"
K=${POD_KEY:+-i $POD_KEY}
cd "$(dirname "$0")/.."
rsync -avP -e "ssh -p $POD_PORT $K" root@$POD_HOST:/workspace/ram-batch/results/ results/
