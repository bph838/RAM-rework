"""CPU FALLBACK check (brief section 7: the new file must be no slower than today's at batch 1 on the processor).
Run with .venv-gpu, i.e. the onnxruntime-directml build with ONLY the CPUExecutionProvider, which is what the app falls back to on a PC without a usable
card. Indicative only: CLAUDE.md says timings belong on DirectML on the card; this answers a different question (does the fallback get worse?).
.venv-gpu\\Scripts\\python src/bench_cpu.py --models models/ram_plus_int8.onnx,models/ram_fp32_dyn.onnx,models/ram_fp16_dyn.onnx --threads 4"""
import argparse, csv, os, sys, time
import numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(__file__)); from log import log
ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--warmup", type=int, default=1); ap.add_argument("--iters", type=int, default=4); ap.add_argument("--photos", type=int, default=3)
a = ap.parse_args()
X = np.load("data/inputs.npy", mmap_mode="r")[: a.photos]
log(f"CPU fallback check: onnxruntime {ort.__version__}, providers CPU only, {a.threads} threads, {a.photos} photos (batch 1), warm-up {a.warmup}, timed {a.iters} per photo")
rows, outs = [], {}
for path in a.models.split(","):
    name = os.path.splitext(os.path.basename(path))[0]
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; so.intra_op_num_threads = a.threads
    t = time.time(); s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]); log(f"{name}: session in {time.time()-t:.1f}s, providers {s.get_providers()}")
    for _ in range(a.warmup): s.run(None, {"input": np.ascontiguousarray(X[:1])})
    ts = []; ys = []
    for i in range(a.photos):
        x = np.ascontiguousarray(X[i:i+1])
        for _ in range(a.iters): t = time.time(); y = s.run(None, {"input": x})[0]; ts.append((time.time() - t) * 1000)
        ys.append(y[0])
    outs[name] = np.stack(ys); ms = float(np.mean(ts)); sd = float(np.std(ts))
    log(f"{name}: {ms:.0f} ms/photo (sd {sd:.0f}, {len(ts)} calls), finite outputs: {bool(np.isfinite(outs[name]).all())}")
    rows.append(dict(model=name, threads=a.threads, ms_per_photo=round(ms), sd_ms=round(sd), calls=len(ts)))
if "ram_fp32_dyn" in outs:
    for n in outs:
        if n != "ram_fp32_dyn": d = np.abs(outs[n] - outs["ram_fp32_dyn"]); log(f"{n} vs fp32 on the CPU: logit |diff| max {d.max():.3f} mean {d.mean():.4f}")
with open("results/bench_cpu_fallback.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
log("wrote results/bench_cpu_fallback.csv")
