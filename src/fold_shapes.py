"""Graph-plumbing fold, same math: replace Gather(Shape(x), i) by a constant when dimension i of x is a KNOWN number.
The dynamic batch dimension stays dynamic (its Gather is left alone); this never bakes a batch in.
python src/fold_shapes.py --in models/ram_fp32_dyn.onnx --out models/ram_fp32_dyn_folded.onnx
Uses onnx shape inference only (onnx is Apache-2.0). ONNX Runtime's own constant folding then removes the Unsqueeze/Concat nodes that
only depended on those constants (at ORT_ENABLE_BASIC, as the app runs it)."""
import argparse, collections, hashlib, os, sys
import numpy as np, onnx
from onnx import numpy_helper, TensorProto
sys.path.insert(0, os.path.dirname(__file__))
from log import log

ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
log(f"loading {a.inp}"); m = onnx.load(a.inp); g = m.graph
before = collections.Counter(n.op_type for n in g.node); log(f"{len(g.node)} nodes; Gather {before['Gather']}, Shape {before['Shape']}, Concat {before['Concat']}, Unsqueeze {before['Unsqueeze']}")
log("running onnx shape inference (symbolic batch stays symbolic)")
inf = onnx.shape_inference.infer_shapes(m, strict_mode=False, data_prop=True)
dims = {}
for vi in list(inf.graph.value_info) + list(inf.graph.input) + list(inf.graph.output):
    t = vi.type.tensor_type
    if t.HasField("shape"): dims[vi.name] = [d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim]
log(f"known shapes for {len(dims)} tensors; input dims {dims.get('input')}")
consts = {t.name: numpy_helper.to_array(t) for t in g.initializer if t.data_type == TensorProto.INT64 and t.raw_data and len(t.raw_data) <= 256}
for n in g.node:
    if n.op_type == "Constant" and n.attribute and n.attribute[0].t.data_type == TensorProto.INT64: consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
shape_of = {}
for n in g.node:
    if n.op_type == "Shape" and n.input[0] in dims:
        d = dims[n.input[0]]; st = next((x.i for x in n.attribute if x.name == "start"), 0); en = next((x.i for x in n.attribute if x.name == "end"), len(d))
        st = st + len(d) if st < 0 else st; en = en + len(d) if en < 0 else min(en, len(d)); shape_of[n.output[0]] = d[st:en]
new_inits, drop, replaced, kept_dynamic = [], set(), 0, 0
for pos, n in enumerate(g.node):
    if n.op_type == "Gather" and n.input[0] in shape_of and n.input[1] in consts and next((x.i for x in n.attribute if x.name == "axis"), 0) == 0:
        idx = consts[n.input[1]]; vals = shape_of[n.input[0]]
        sel = [vals[int(i)] for i in np.atleast_1d(idx)]
        if all(v is not None and v > 0 for v in sel):
            new_inits.append(numpy_helper.from_array(np.array(sel, dtype=np.int64).reshape(idx.shape), name=n.output[0])); drop.add(pos); replaced += 1
        else: kept_dynamic += 1
log(f"Gather(Shape(x), i) replaced by constants: {replaced}; left alone because the dimension is dynamic (the batch): {kept_dynamic}")
keep = [onnx.NodeProto.FromString(n.SerializeToString()) for pos, n in enumerate(g.node) if pos not in drop]
assert len(keep) == len(g.node) - len(drop), 'node bookkeeping error'
del g.node[:]; g.node.extend(keep); g.initializer.extend(new_inits)
log(f"{len(g.node)} nodes kept of {len(g.node) + len(drop)}; saving {a.out}"); onnx.save(m, a.out)
after = collections.Counter(n.op_type for n in onnx.load(a.out).graph.node)
print(f"nodes {sum(before.values())} -> {sum(after.values())} | Gather {before['Gather']} -> {after['Gather']}, Shape {before['Shape']} -> {after['Shape']}")
h = hashlib.sha256(open(a.out, "rb").read()).hexdigest(); print(a.out, os.path.getsize(a.out), "bytes sha256", h)
