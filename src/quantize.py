"""Make a lower-precision variant. Local (.venv-export) or on the pod.
python src/quantize.py --mode fp16 --in models/ram_fp32_dyn.onnx --out models/ram_fp16_dyn.onnx
fp16: onnxconverter_common.float16.convert_float_to_float16 (MIT), keep_io_types=True so the input and output stay float32 and the app's
code does not change. Nothing else about the graph is changed. int8 is not implemented here yet (brief section 4.3)."""
import argparse, collections, hashlib, os, sys
import onnx
sys.path.insert(0, os.path.dirname(__file__))
from log import log

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["fp16"], required=True); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--block-ops", default="", help="comma-separated op types to keep in float32 (e.g. Softmax,LayerNormalization)")
a = ap.parse_args()
from onnxconverter_common import float16
import onnxconverter_common
log(f"onnxconverter_common {getattr(onnxconverter_common, '__version__', '?')}, onnx {onnx.__version__}; loading {a.inp} ({os.path.getsize(a.inp)} bytes)")
m = onnx.load(a.inp)
before = collections.Counter(n.op_type for n in m.graph.node)
log(f"{len(m.graph.node)} nodes; converting to fp16, keep_io_types=True, op_block_list={a.block_ops or 'none'}")
blk = [o for o in a.block_ops.split(",") if o]
m16 = float16.convert_float_to_float16(m, keep_io_types=True, op_block_list=(float16.DEFAULT_OP_BLOCK_LIST + blk) if blk else None)
# The converter retypes value_info to fp16 but leaves a Cast(to=float32) alone, so a float32 Cast feeding fp16 consumers is inconsistent
# (ORT refuses to load: "Type (tensor(float16)) of output arg ... does not match expected type (tensor(float))"). Make such casts produce fp16.
vi = {v.name: v.type.tensor_type.elem_type for v in m16.graph.value_info}
fixed = []
for n in m16.graph.node:
    if n.op_type == "Cast" and n.output[0] in vi:
        for at in n.attribute:
            if at.name == "to" and at.i == onnx.TensorProto.FLOAT and vi[n.output[0]] == onnx.TensorProto.FLOAT16:
                at.i = onnx.TensorProto.FLOAT16; fixed.append(n.name)
log(f"fix-up: {len(fixed)} Cast node(s) changed from to=float32 to to=float16 to match their declared type: {fixed[:5]}")
after = collections.Counter(n.op_type for n in m16.graph.node)
log(f"{len(m16.graph.node)} nodes after (Cast nodes: {before['Cast']} -> {after['Cast']})")
log(f"input {[(i.name, i.type.tensor_type.elem_type) for i in m16.graph.input]}, output {[(o.name, o.type.tensor_type.elem_type) for o in m16.graph.output]} (1 = float32)")
onnx.save(m16, a.out)
h = hashlib.sha256()
with open(a.out, "rb") as f:
    for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
print(a.out, os.path.getsize(a.out), "bytes sha256", h.hexdigest())
