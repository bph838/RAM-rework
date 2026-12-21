#!/usr/bin/env bash
# Run ON the pod (or any Linux/Mac box). Pulls the 200 photos from the private bucket, then rebuilds data/inputs.npy
# with src/preprocess.py (same sorted order as src/make_reference.py).
# Credentials come from the environment, never from this file or from chat:
#   export AWS_ACCESS_KEY_ID=...  AWS_SECRET_ACCESS_KEY=...  (a READ-ONLY IAM user for this bucket is best)
# Usage: bash pod/pull_from_s3.sh
# Needs: numpy and Pillow (pod/setup_pod.sh installs them). The tag lists and today's logits/tags arrive with
# pod/push_to_pod.sh (small files, no photos). Photos stay out of git; refer to them by index only.
set -euo pipefail
: "${AWS_ACCESS_KEY_ID:?set AWS_ACCESS_KEY_ID}" "${AWS_SECRET_ACCESS_KEY:?set AWS_SECRET_ACCESS_KEY}"
export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-eu-west-2}
BUCKET=${BUCKET:-s3://pirovai-ram-photos}
cd "$(dirname "$0")/.."
# RunPod's environment file resets PATH, so activate the venv here, after any env loading.
[ -f /workspace/venv/bin/activate ] && . /workspace/venv/bin/activate
mkdir -p data/photos

command -v aws >/dev/null || python -m pip install -q awscli

echo "[$(date +%T)] syncing photos from the bucket"
aws s3 sync "$BUCKET/photos/" data/photos/ --only-show-errors
N=$(find data/photos -maxdepth 1 -type f -name '*.jpg' | wc -l)
echo "photos: $N"
[ "$N" -eq 200 ] || { echo "expected 200 photos, got $N"; exit 1; }

echo "[$(date +%T)] rebuilding inputs.npy with preprocess.py (about 25 s)"
python - <<'PY'
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, "src")
import preprocess as pp
photos = sorted(p for p in glob.glob("data/photos/*") if os.path.isfile(p) and os.path.splitext(p)[1].lower() in pp.IMAGE_EXTS)
t = time.time(); xs = [pp.preprocess(p)[0] for p in photos]
X = np.stack(xs); np.save("data/inputs.npy", X)
json.dump(photos, open("data/photo_order.json", "w"))
print(f"inputs.npy {X.shape} {X.dtype} in {time.time()-t:.0f}s")
assert X.shape == (200, 3, 384, 384), "unexpected shape"
PY
sha256sum data/inputs.npy
echo "Compare that hash with the local one: sha256sum data/inputs.npy (Git Bash). A mismatch means the pod's Pillow/numpy decodes differently."
echo OK
