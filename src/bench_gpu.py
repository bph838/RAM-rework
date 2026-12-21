"""Time a model on the card with DirectML, the way the app runs it. The ONLY place timings are taken (CLAUDE.md).
.venv-gpu\\Scripts\\python src/bench_gpu.py --model models/ram_fp32_dyn.onnx [--batches 1,2,4,8] [--warmup 3] [--iters 12] [--name fp32_dyn]
Session options as the app: ORT_ENABLE_BASIC, memory pattern off, DmlExecutionProvider (device 0, high_performance).
For each batch size: first call (a new shape; the card may prepare work), 3 warm-up calls, then the mean of 12 timed calls.
While timing it samples nvidia-smi (GPU utilisation, memory used) and records what ELSE was using the card before the run.
Real photos from data/inputs.npy are the input. Writes results/bench_<name>.csv. Batch 1 is run again at the end to show drift."""
import argparse, csv, os, subprocess, sys, threading, time
import numpy as np
import onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__))
from log import log

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--batches", default="1,2,4,8")
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--iters", type=int, default=12)
ap.add_argument("--name", default=None)
a = ap.parse_args()
name = a.name or os.path.splitext(os.path.basename(a.model))[0]

def smi():
    r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    u, m = [float(v) for v in r.stdout.strip().split(",")]; return u, m

class Sampler(threading.Thread):
    def __init__(self): super().__init__(daemon=True); self.stop = False; self.u = []; self.m = []
    def run(self):
        while not self.stop:
            try: u, m = smi(); self.u.append(u); self.m.append(m)
            except Exception: pass
            time.sleep(0.2)

log(f"bench start: {a.model} ({os.path.getsize(a.model)} bytes), onnxruntime {ort.__version__}, providers available {ort.get_available_providers()}")
u0, m0 = smi(); log(f"card before the run: {u0:.0f}% utilisation, {m0:.0f} MiB used by everything on the card (other programs add noise)")
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; so.enable_mem_pattern = False
t = time.time()
s = ort.InferenceSession(a.model, so, providers=[("DmlExecutionProvider", {"device_id": 0, "performance_preference": "high_performance"})])
log(f"session created in {time.time()-t:.1f}s; providers in use: {s.get_providers()}")
inp = s.get_inputs()[0]; fixed = inp.shape[0] if isinstance(inp.shape[0], int) else None
log(f"input {inp.name} {inp.shape}, output {s.get_outputs()[0].shape}" + (f" (batch fixed at {fixed})" if fixed else ""))
X = np.load("data/inputs.npy", mmap_mode="r")
rows = []
order = [int(b) for b in a.batches.split(",")]; order.append(order[0])      # repeat the first batch at the end
for k, b in enumerate(order):
    again = k == len(order) - 1 and len(order) > 1
    if fixed and b != fixed: log(f"batch {b}: skipped, model input is fixed at {fixed}"); continue
    x = np.ascontiguousarray(X[:b]); label = f"{b}" + (" (again)" if again else "")
    t = time.time(); y = s.run(None, {inp.name: x})[0]; first = (time.time() - t) * 1000
    log(f"batch {label}: first call {first:.0f} ms (output {y.shape})")
    for _ in range(a.warmup): s.run(None, {inp.name: x})
    smp = Sampler(); smp.start(); times = []
    for i in range(a.iters):
        t = time.time(); s.run(None, {inp.name: x}); times.append((time.time() - t) * 1000)
    smp.stop = True; smp.join(1)
    ms = float(np.mean(times)); sd = float(np.std(times))
    util = float(np.mean(smp.u)) if smp.u else float("nan"); mem = float(np.max(smp.m)) if smp.m else float("nan")
    log(f"batch {label}: {ms:.1f} ms/call (sd {sd:.1f}), {ms/b:.1f} ms/photo, GPU {util:.0f}% util, {mem:.0f} MiB peak")
    rows.append(dict(model=name, batch=label, first_call_ms=round(first, 1), ms_per_call=round(ms, 1), sd_ms=round(sd, 1), ms_per_photo=round(ms / b, 1),
                     gpu_util_pct=round(util), gpu_mem_mib_peak=round(mem), mem_before_run_mib=round(m0), util_before_run_pct=round(u0)))
os.makedirs("results", exist_ok=True)
out = f"results/bench_{name}.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\n{'batch':>9} {'first ms':>9} {'ms/call':>9} {'ms/photo':>9} {'GPU %':>6} {'MiB':>6}")
for r in rows: print(f"{r['batch']:>9} {r['first_call_ms']:>9} {r['ms_per_call']:>9} {r['ms_per_photo']:>9} {r['gpu_util_pct']:>6} {r['gpu_mem_mib_peak']:>6}")
b1 = next((r for r in rows if r["batch"] == "1"), None)
for r in rows:
    if b1 and r["batch"] not in ("1", "1 (again)"): print(f"batch {r['batch']}: {100*(1 - r['ms_per_photo']/b1['ms_per_photo']):+.0f}% per photo vs batch 1 (negative = slower; brief's bar: at least 15% cheaper at batch 8)")
log(f"wrote {out}")
