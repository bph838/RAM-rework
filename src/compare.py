"""Correctness on the pod (CPU build of onnxruntime; NOT for timing).
python src/compare.py --model models/ram_fp32_dyn.onnx [--pt] [--n 200]
 --pt first checks RamLogits against upstream's own arithmetic, then saves data/logits_pytorch.npy."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from log import log
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--pt", action="store_true")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--batches", default="1,2,4,8")
a = ap.parse_args()
log(f"compare start: model {a.model}, n={a.n}, batches {a.batches}, pt={a.pt}")
X = np.load("data/inputs.npy", mmap_mode="r")[: a.n]
names = [l.rstrip("\r\n") for l in open("data/ram_tag_list.txt", encoding="utf-8")]
thr = np.array([float(l) for l in open("data/ram_tag_list_threshold.txt")], dtype=np.float32)

def pick(l, top=40):
    p = 1 / (1 + np.exp(-l.astype(np.float64)))
    k = np.where((thr < 1) & (p > thr))[0]
    return list(k[np.argsort(-p[k])][:top])

def tagstats(A, B, label):   # B = reference
    kept = [len(set(pick(x)) & set(pick(y))) / max(1, len(pick(y))) for x, y in zip(A, B)]
    new = [len(set(pick(x)) - set(pick(y))) for x, y in zip(A, B)]
    d = np.abs(A - B)
    print(f"{label}: logit |diff| max {d.max():.4f} mean {d.mean():.5f} | ref tags kept mean {np.mean(kept):.4f} min {min(kept):.3f} | new tags/photo {np.mean(new):.2f}")
    return np.array(kept)

if a.pt:
    import torch
    from ram_wrapper import load_ram, RamLogits, upstream_logits
    m = load_ram(); w = RamLogits(m).eval()
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(X[:4]))
        d = (w(x) - upstream_logits(m, x)).abs().max().item()
        print("RamLogits vs upstream arithmetic (4 photos): max |diff|", d)
        one = torch.cat([w(x[i:i+1]) for i in range(4)])
        print("RamLogits batch 4 vs singly: max |diff|", (w(x) - one).abs().max().item())
        out = torch.cat([w(torch.from_numpy(np.ascontiguousarray(X[i:i+8]))) for i in range(0, len(X), 8)]).numpy()
    np.save("data/logits_pytorch.npy", out); print("saved data/logits_pytorch.npy", out.shape)

import onnxruntime as ort
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
log("loading ONNX model into onnxruntime (CPU build)")
s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
log("model loaded")
print("model", a.model, "input", s.get_inputs()[0].shape, "output", s.get_outputs()[0].shape)
today = np.load("data/logits_today_dml.npy")[: len(X)]
pt = np.load("data/logits_pytorch.npy")[: len(X)] if os.path.exists("data/logits_pytorch.npy") else None
res = {}
for b in [int(v) for v in a.batches.split(",")]:
    log(f"batch {b}: running {len(X)} photos in {-(-len(X)//b)} calls (CPU correctness run, not a timing)")
    chunks = []; t0 = time.time()
    for k, i in enumerate(range(0, len(X), b)):
        chunks.append(s.run(None, {"input": np.ascontiguousarray(X[i:i+b])})[0])
        if k % max(1, (-(-len(X)//b)) // 5) == 0 or i + b >= len(X): log(f"  batch {b}: {min(i+b, len(X))}/{len(X)} photos, {time.time()-t0:.0f}s elapsed")
    L = np.concatenate(chunks)
    res[b] = L
    if pt is not None: tagstats(L, pt, f"batch {b} vs PyTorch")
    tagstats(L, today, f"batch {b} vs today (DML reference)")
b1 = res.get(1)
for b, L in res.items():
    if b != 1 and b1 is not None: print(f"batch independence: batch {b} vs batch 1 max |diff| {np.abs(L - b1).max():.2e}")
log("position test: same photo at positions 0..3 of a batch of 4")
# same photo in different positions of a batch of 4 (shuffled neighbours)
i0 = 0; rng = np.random.default_rng(0); outs = []
for pos in range(4):
    idx = list(rng.choice(np.arange(1, len(X)), 3, replace=False)); idx.insert(pos, i0)
    outs.append(s.run(None, {"input": np.ascontiguousarray(X[idx])})[0][pos])
print("same photo at positions 0..3 of a batch of 4: max spread", np.ptp(np.stack(outs), axis=0).max())
# mixed batch: the most different photos (darkest, brightest, flattest, most contrasty by tensor statistics) in ONE batch
if 1 in res and len(X) >= 16:
    log("mixed batch test: extremes in one batch of 8, each compared with the same photo alone")
    mu = np.array([float(X[i].mean()) for i in range(len(X))]); sd = np.array([float(X[i].std()) for i in range(len(X))])
    idx = []
    for k in list(np.argsort(mu)[:2]) + list(np.argsort(mu)[-2:]) + list(np.argsort(sd)[:2]) + list(np.argsort(sd)[-2:]):
        if int(k) not in idx: idx.append(int(k))
    idx = idx[:8]
    out = s.run(None, {"input": np.ascontiguousarray(X[idx])})[0]
    print(f"mixed batch of {len(idx)} extreme photos (indices {idx}): max |diff| vs each alone {np.abs(out - res[1][idx]).max():.2e}")
    if pt is not None: tagstats(out, pt[idx], "mixed batch vs PyTorch")
log("compare done")
