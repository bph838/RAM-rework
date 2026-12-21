#!/usr/bin/env bash
# Run ON the pod (or any Linux/Mac box). Pulls tensors, reference outputs and tag lists from the private bucket.
# Credentials come from the environment, never from this file or from chat:
#   export AWS_ACCESS_KEY_ID=...  AWS_SECRET_ACCESS_KEY=...  (a READ-ONLY IAM user for this bucket is best)
# Usage: bash pod/pull_from_s3.sh            # tensors + reference + tag lists (all the pod needs, ~340 MB)
#        WITH_PHOTOS=1 bash pod/pull_from_s3.sh   # also the 200 photos (only if you need to re-preprocess)
set -euo pipefail
: "${AWS_ACCESS_KEY_ID:?set AWS_ACCESS_KEY_ID}" "${AWS_SECRET_ACCESS_KEY:?set AWS_SECRET_ACCESS_KEY}"
export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-eu-west-2}
BUCKET=${BUCKET:-s3://pirovai-ram-photos}
cd "$(dirname "$0")/.."
mkdir -p data

command -v aws >/dev/null || python -m pip install -q awscli

aws s3 sync "$BUCKET/data/" data/ --only-show-errors
if [ "${WITH_PHOTOS:-0}" = "1" ]; then
  aws s3 sync "$BUCKET/photos/" data/photos/ --only-show-errors
fi
ls -lh data | head -20
python - <<'PY'
import numpy as np
x = np.load("data/inputs.npy", mmap_mode="r")
print("inputs.npy", x.shape, x.dtype)
assert x.shape == (200, 3, 384, 384), "unexpected shape"
PY
echo OK
