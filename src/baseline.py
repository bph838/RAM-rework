"""Step 1: run today's file on N photos, batch 1. Usage: python baseline.py --provider cpu|dml [--threads 4]"""
import argparse, glob, os, sys, time
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__))
import preprocess as pp

ap = argparse.ArgumentParser()
ap.add_argument("--provider", required=True, choices=["cpu", "dml"])
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--model", default="models/ram_plus_int8.onnx")
ap.add_argument("--n", type=int, default=5)
a = ap.parse_args()

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
if a.provider == "dml":
    so.enable_mem_pattern = False
    providers = [("DmlExecutionProvider", {"device_id": 0, "performance_preference": "high_performance"})]
else:
    so.intra_op_num_threads = a.threads
    providers = ["CPUExecutionProvider"]
t = time.time()
s = ort.InferenceSession(a.model, so, providers=providers)
print(f"ort {ort.__version__}  providers={s.get_providers()}  load={time.time()-t:.1f}s")
print("input", s.get_inputs()[0].name, s.get_inputs()[0].shape, "output", s.get_outputs()[0].name, s.get_outputs()[0].shape)
names, thr = pp.load_tags()
photos = sorted(glob.glob("data/photos/*"))[: a.n]
xs = [pp.preprocess(p) for p in photos]

def run(x): return s.run(None, {"input": x})[0]

warm, reps = (3, 12) if a.provider == "dml" else (1, 3)
for _ in range(warm): run(xs[0])
t = time.perf_counter()
for _ in range(reps): run(xs[0])
print(f"timing on photo 0: mean of {reps} after {warm} warm-up = {(time.perf_counter()-t)/reps*1000:.1f} ms")

per = []
for i, x in enumerate(xs):
    t = time.perf_counter(); y = run(x); per.append((time.perf_counter() - t) * 1000)
    tags = pp.pick(y[0], names, thr)
    print(f"[{i}] {per[-1]:.0f} ms  {len(tags)} tags: " + ", ".join(f"{n} {p:.2f}" for n, p in tags[:12]) + (" ..." if len(tags) > 12 else ""))
print(f"mean over the {len(xs)} photos (one call each): {np.mean(per):.1f} ms")
