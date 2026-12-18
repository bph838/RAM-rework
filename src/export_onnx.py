"""Export RAM++ with a dynamic batch. Usage: python src/export_onnx.py --opset 17 --exporter classic|dynamo --out models/ram_fp32_dyn.onnx"""
import argparse, hashlib, os, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
from ram_wrapper import load_ram, RamLogits

ap = argparse.ArgumentParser()
ap.add_argument("--opset", type=int, default=17)
ap.add_argument("--exporter", choices=["classic", "dynamo"], default="classic")
ap.add_argument("--out", required=True)
a = ap.parse_args()

model = RamLogits(load_ram()).eval()
x = torch.randn(2, 3, 384, 384)   # trace at batch 2 so a baked-in 1 cannot hide
kw = dict(input_names=["input"], output_names=["output"], opset_version=a.opset)
with torch.no_grad():
    if a.exporter == "classic":
        torch.onnx.export(model, x, a.out, dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, **kw)
    else:
        torch.onnx.export(model, (x,), a.out, dynamo=True, dynamic_shapes={"image": {0: torch.export.Dim("batch", min=1, max=64)}}, **kw)
sz = os.path.getsize(a.out)
print(a.out, sz, "bytes", "sha256", hashlib.sha256(open(a.out, "rb").read()).hexdigest())
