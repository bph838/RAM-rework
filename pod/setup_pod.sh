#!/usr/bin/env bash
# Run ON the RunPod pod (PyTorch template). Idempotent. Usage: bash pod/setup_pod.sh
set -euo pipefail
cd "$(dirname "$0")/.."
UPSTREAM_SHA=7cb804a8609e9f4b1a50b7f31436d2df40bb9481   # xinyu1205/recognize-anything main, 2026-12-18
mkdir -p vendor models data results

# Ubuntu's Python refuses system-wide pip (PEP 668). Use a venv on the volume that still sees the pod's torch.
[ -d /workspace/venv ] || python3 -m venv --system-site-packages /workspace/venv
# RunPod keeps the pod's environment variables here; plain ssh sessions do not load them.
[ -f /etc/rp_environment ] && { set -a; . /etc/rp_environment; set +a; }
# (that file resets PATH, so activate the venv after loading it)
. /workspace/venv/bin/activate

echo "[$(date +%T)] installing packages into the venv (quiet; takes a few minutes)"
python -m pip install -q onnx onnxscript onnxruntime onnxconverter-common numpy Pillow pillow-heif huggingface_hub \
    "transformers==4.38.2" "timm==0.4.12" fairscale scipy

echo "[$(date +%T)] getting the upstream code at the pinned commit"
if [ ! -d vendor/recognize-anything ]; then
  git clone -q https://github.com/xinyu1205/recognize-anything vendor/recognize-anything
fi
git -C vendor/recognize-anything checkout -q "$UPSTREAM_SHA"

echo "[$(date +%T)] downloading the RAM++ checkpoint (3 GB) and recording its hash"
# original RAM++ checkpoint (Hugging Face: xinyu1205/recognize-anything-plus-model; verify the name if this 404s)
python - <<'PY'
from huggingface_hub import hf_hub_download
import hashlib, os, shutil
p = hf_hub_download("xinyu1205/recognize-anything-plus-model", "ram_plus_swin_large_14m.pth")
dst = "models/ram_plus_swin_large_14m.pth"
if not os.path.exists(dst): shutil.copy(p, dst)
h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
print("checkpoint", dst, os.path.getsize(dst), "bytes sha256", h)
PY

echo "[$(date +%T)] fetching today's int8 file and checking its hash"
# today's int8 file, to compare against (the app's file; hash must match the brief)
if [ ! -f models/ram_plus_int8.onnx ]; then
  curl -L -o models/ram_plus_int8.onnx https://huggingface.co/anakhiu/ram-plus-onnx-int8/resolve/main/ram_plus_int8.onnx
fi
echo "44836da6724dcbdd7446632599c190426af96bd47d4457d47d876b019e10f8bd  models/ram_plus_int8.onnx" | sha256sum -c -
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo OK
