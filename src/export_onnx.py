"""Export RAM++ with a dynamic batch. Usage: python src/export_onnx.py --opset 17 --exporter classic|dynamo --out models/ram_fp32_dyn.onnx"""
import argparse, hashlib, os, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
from log import log
from ram_wrapper import load_ram, RamLogits

ap = argparse.ArgumentParser()
ap.add_argument("--opset", type=int, default=17)
ap.add_argument("--exporter", choices=["classic", "dynamo"], default="classic")
ap.add_argument("--out", required=True)
a = ap.parse_args()

log(f'export start: opset {a.opset}, exporter {a.exporter}, torch {torch.__version__}, out {a.out}')
log('loading checkpoint (CPU)')
model = RamLogits(load_ram()).eval()
log('model ready; tracing and exporting (no output until the file is written, typically 1-3 min)')
x = torch.randn(2, 3, 384, 384)   # trace at batch 2 so a baked-in 1 cannot hide
kw = dict(input_names=["input"], output_names=["output"], opset_version=a.opset)
with torch.no_grad():
    if a.exporter == "classic":
        torch.onnx.export(model, x, a.out, dynamo=False, dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, **kw)   # dynamo=False: torch>=2.9 defaults to the new exporter
    else:
        torch.onnx.export(model, (x,), a.out, dynamo=True, dynamic_shapes={"image": {0: torch.export.Dim("batch", min=1, max=64)}}, **kw)
log(f'exported, file written: {os.path.getsize(a.out)} bytes; hashing')
import glob
files = [a.out] + sorted(f for f in glob.glob(os.path.join(os.path.dirname(a.out) or ".", "*")) if f != a.out and not f.endswith((".pth", ".onnx")) and os.path.getmtime(f) >= os.path.getmtime(a.out) - 600)
for f in files[:1] + [f for f in files[1:] if not os.path.isdir(f)][:0]:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""): h.update(chunk)
    print(f, os.path.getsize(f), "bytes", "sha256", h.hexdigest())
print("other files written next to it (external tensor data):", len(files) - 1)
log('export done')
