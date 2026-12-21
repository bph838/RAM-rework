"""Find shape constants in an exported graph that have the TRACE batch baked in.
python src/find_batch_consts.py --model models/c17/ram_fp32_dyn.onnx --traced 2
Lists Reshape/Expand/Tile/ConstantOfShape/Concat/Slice/Gather inputs that are small int64 constants whose FIRST element equals the
traced batch (where the batch would sit in a shape), grouped by module path. Reads the graph only (no weights are run)."""
import argparse, collections
import numpy as np
import onnx
sys_path = __import__('sys').path.insert(0, __import__('os').path.dirname(__file__))
from log import log
from onnx import numpy_helper

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--traced", type=int, default=2)
ap.add_argument("--show", type=int, default=40)
a = ap.parse_args()

log('loading graph (no weights)')
m = onnx.load(a.model, load_external_data=False)
g = m.graph
consts = {}
for t in g.initializer:
    if t.data_type == onnx.TensorProto.INT64 and int(np.prod(t.dims) if t.dims else 1) <= 12:
        consts[t.name] = numpy_helper.to_array(t).reshape(-1)
for n in g.node:
    if n.op_type == "Constant" and n.attribute and n.attribute[0].t.data_type == onnx.TensorProto.INT64:
        v = numpy_helper.to_array(n.attribute[0].t).reshape(-1)
        if v.size <= 12: consts[n.output[0]] = v
print(f"graph: {len(g.node)} nodes, {len(consts)} small int64 constants; traced batch = {a.traced}")
print("graph input", [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.input if i.name == "input"])

SHAPE_OPS = {"Reshape", "Expand", "Tile", "ConstantOfShape", "Slice", "Concat", "Unsqueeze", "Squeeze", "Range", "Gather"}
hits = []
for n in g.node:
    if n.op_type not in SHAPE_OPS: continue
    for k, x in enumerate(n.input):
        v = consts.get(x)
        if v is None or v.size == 0: continue
        # a shape tensor: batch is element 0. For Concat/Slice/Gather any element equal to the batch is suspicious but noisier.
        if n.op_type in ("Reshape", "Expand", "Tile", "ConstantOfShape") and k == (0 if n.op_type == "ConstantOfShape" else 1) and v[0] == a.traced:
            hits.append((n.op_type, n.name, x, v.tolist()))
        elif n.op_type == "Concat" and v.size and v[0] == a.traced:
            hits.append((n.op_type, n.name, x, v.tolist()))

print(f"\n{len(hits)} suspicious shape constants (first element == {a.traced})")
by = collections.Counter(h[0] for h in hits); print("by op:", dict(by))
def where(name):
    parts = [p for p in name.split("/") if p]
    return "/".join(parts[:-1][:6]) if parts else name
grp = collections.defaultdict(list)
for h in hits: grp[where(h[1])].append(h)
print(f"in {len(grp)} module paths; first {a.show}:")
for path, hs in list(grp.items())[:a.show]:
    print(f"  {path}: " + "; ".join(f"{h[0]} {h[3]}" for h in hs[:3]))

# For comparison: the same ops with a dynamic shape (built from Shape/Gather) are fine and not listed. Count Reshapes by shape source.
res = [n for n in g.node if n.op_type == "Reshape"]
const_shape = sum(1 for n in res if n.input[1] in consts)
print(f"\nReshape nodes: {len(res)} total, {const_shape} with a fully constant shape, {sum(1 for n in res if n.input[1] in consts and consts[n.input[1]][0] == -1)} of those start with -1 (batch inferred, fine)")
