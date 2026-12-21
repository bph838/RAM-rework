"""Which nodes run on the card (DirectML) and which fall back to the CPU. Local, .venv-gpu. NOT a timing (profiling adds overhead).
.venv-gpu\\Scripts\\python src/inspect_nodes.py --model models/ram_fp32_dyn.onnx [--batches 1,8] [--top 12]
 1. Session creation with verbose logging: ORT's own report of how nodes were assigned to providers (raw excerpt saved to data/, gitignored).
 2. ORT profiler over a few calls per batch size: per provider, node count and summed kernel time; heaviest CPU nodes and CPU op types.
Caveat: DirectML kernels are asynchronous, so their profiled time may be dispatch time, not GPU time. Compare CPU vs DML node COUNTS and
the CPU share with that in mind; wall-clock timing is in bench_gpu.py."""
import argparse, collections, json, os, re, sys, tempfile
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__))
from log import log

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--batches", default="1,8")
ap.add_argument("--calls", type=int, default=4); ap.add_argument("--top", type=int, default=12)
ap.add_argument("--name", default=None)
a = ap.parse_args()
name = a.name or os.path.splitext(os.path.basename(a.model))[0]
os.makedirs("data", exist_ok=True)

def make_session(verbose, profile=None):
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; so.enable_mem_pattern = False
    if verbose: so.log_severity_level = 0
    if profile: so.enable_profiling = True; so.profile_file_prefix = profile
    return ort.InferenceSession(a.model, so, providers=[("DmlExecutionProvider", {"device_id": 0, "performance_preference": "high_performance"})])

# 1. placement report from ORT's verbose log (it writes to the C stderr, so capture the file descriptor)
log("1. creating a session with verbose logging to read ORT's node placement report")
cap = os.path.join("data", f"ort_verbose_{name}.log")
sys.stderr.flush(); saved = os.dup(2); fd = os.open(cap, os.O_WRONLY | os.O_CREAT | os.O_TRUNC); os.dup2(fd, 2)
try: s = make_session(True)
finally: sys.stderr.flush(); os.dup2(saved, 2); os.close(fd); os.close(saved)
txt = open(cap, encoding="utf-8", errors="replace").read().splitlines()
log(f"verbose log: {len(txt)} lines saved to {cap} (gitignored)")
hits = [l for l in txt if re.search(r"placed on|Number of nodes|Node placements|not assigned|assigned to", l)]
print("\nORT placement lines:")
for l in hits[:25]: print("  " + re.sub(r"^\S+\s+\S+\s+\S+\s+", "", l.replace("\x1b[0m", "").strip())[:220])
if not hits: print("  (none found: this build did not print a placement summary; the profiler below is the evidence)")
print("providers in use:", s.get_providers())
# graph size, for context
try:
    import onnx
    g = onnx.load(a.model, load_external_data=False).graph
    print(f"graph in the file: {len(g.node)} nodes; op types (top 8): {collections.Counter(n.op_type for n in g.node).most_common(8)}")
except ImportError:
    print("(onnx package not in this venv: graph size not shown; the exporter's own count is 4,830 nodes)")

# 2. profile
X = np.load("data/inputs.npy", mmap_mode="r")
res = {}
for b in [int(v) for v in a.batches.split(",")]:
    log(f"2. profiling batch {b}: 2 warm-up + {a.calls} calls")
    s = make_session(False, profile=os.path.join("data", f"ort_profile_{name}_b{b}"))
    x = np.ascontiguousarray(X[:b]); inp = s.get_inputs()[0].name
    for _ in range(2): s.run(None, {inp: x})      # warm-up calls are inside the profile too; all figures are per call over (2 + calls)
    for _ in range(a.calls): s.run(None, {inp: x})
    path = s.end_profiling(); ev = json.load(open(path))
    nodes = [e for e in ev if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    by_prov = collections.defaultdict(lambda: [0, 0.0]); cpu = []
    per_node = collections.defaultdict(lambda: [0.0, "", ""])
    for e in nodes:
        pr = e["args"].get("provider", "?"); by_prov[pr][0] += 1; by_prov[pr][1] += e["dur"]
        if pr.startswith("CPU"):
            n = per_node[e["name"]]; n[0] += e["dur"]; n[1] = e["args"].get("op_name", "?"); n[2] = e["name"]
    calls = a.calls + 2
    print(f"\nbatch {b}: profiled node executions per provider (over {calls} calls; kernel-time events)")
    tot = sum(v[1] for v in by_prov.values())
    for pr, (c, d) in sorted(by_prov.items()):
        print(f"  {pr:26s} {c//calls:5d} nodes/call   {d/calls/1000:8.2f} ms/call summed ({100*d/tot:.1f}% of summed kernel time)")
    ops = collections.defaultdict(lambda: [0, 0.0])
    for nm, (d, op, _) in per_node.items(): ops[op][0] += 1; ops[op][1] += d
    print(f"  CPU nodes by op type (distinct nodes, ms/call): " + ", ".join(f"{op} x{c} {d/calls/1000:.2f}" for op, (c, d) in sorted(ops.items(), key=lambda kv: -kv[1][1])[:10]))
    print(f"  heaviest {a.top} CPU nodes (ms/call):")
    for nm, (d, op, _) in sorted(per_node.items(), key=lambda kv: -kv[1][0])[:a.top]: print(f"    {d/calls/1000:7.3f}  {op:14s} {nm.replace('_kernel_time','')[:90]}")
    res[b] = {pr: dict(nodes_per_call=c // calls, ms_per_call=round(d / calls / 1000, 2)) for pr, (c, d) in by_prov.items()}
json.dump(res, open(f"results/inspect_nodes_{name}.json", "w"), indent=1)
log(f"wrote results/inspect_nodes_{name}.json")
