"""Step 3 (run on the pod, venv active): original RAM++ in PyTorch.
 A. upstream's own inference on a few photos (its own transform), tags printed by photo index only
 B. RamLogits vs upstream's own arithmetic (per-photo loop) on the reference tensors
 C. RamLogits vs today's int8 logits (DirectML) on all photos: logit and tag-level agreement
 D. batch independence in PyTorch: same photo alone / in a batch / at different positions"""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from log import log
import ram_wrapper as rw
import preprocess as pp

dev = "cuda"
t = time.time(); m = rw.load_ram().to(dev); print(f"model loaded in {time.time()-t:.0f}s; params {sum(p.numel() for p in m.parameters())/1e6:.0f}M")
net = rw.RamLogits(m).to(dev).eval()
X = np.load("data/inputs.npy"); order = json.load(open("data/photo_order.json"))
L_dml = np.load("data/logits_today_dml.npy"); names, thr = pp.load_tags()

# A. upstream's own inference code and transform
from PIL import Image
from ram import get_transform, inference_ram
tf = get_transform(image_size=384)
log("section A")
print("\nA. upstream inference_ram (its own transform) vs today's tags, photos 0-2")
today = json.load(open("data/tags_today_dml.json"))
for i in range(3):
    img = tf(Image.open(order[i]).convert("RGB")).unsqueeze(0).to(dev)
    up = set(t.strip() for t in inference_ram(img, m)[0].split("|"))
    td = set(today[i]); print(f"  photo {i}: upstream {len(up)} tags, today {len(td)}, shared {len(up & td)}, only upstream {len(up-td)}, only today {len(td-up)}")

# B. RamLogits vs upstream arithmetic
log("section B")
print("\nB. RamLogits vs upstream arithmetic (8 photos, fp32)")
x = torch.from_numpy(X[:8]).to(dev)
with torch.no_grad(): a = net(x); b = rw.upstream_logits(m, x)
print("  max |diff|", float((a - b).abs().max()), " mean |diff|", float((a - b).abs().mean()))

# C. all photos, batches of 8, vs today's int8 DirectML logits
log("section C")
print("\nC. RamLogits (fp32, PyTorch, batches of 8) vs today's int8 file on DirectML, all photos")
out = []
with torch.no_grad():
    for i in range(0, len(X), 8): out.append(net(torch.from_numpy(X[i:i+8]).to(dev)).cpu().numpy())
P = np.concatenate(out); np.save("data/logits_pt_fp32.npy", P)
d = np.abs(P - L_dml); print(f"  logits: mean |diff| {d.mean():.4f}  max {d.max():.3f}")
tp = [[n for n, _ in pp.pick(l, names, thr)] for l in P]; td = [[n for n, _ in pp.pick(l, names, thr)] for l in L_dml]
kept = np.array([len(set(a) & set(b)) / len(b) for a, b in zip(tp, td) if b]); new = np.array([len(set(a) - set(b)) for a, b in zip(tp, td)])
print(f"  tags: PyTorch keeps {kept.mean()*100:.1f}% of today's DML tags (worst {kept.min()*100:.0f}%), new tags/photo {new.mean():.2f}")
print("  worst 5 photos by agreement (index, kept%):", [(int(i), round(float(kept[i]) * 100)) for i in np.argsort(kept)[:5]])
# same comparison for today's CPU logits, to separate "int8 vs fp32" from provider noise
Lc = np.load("data/logits_today_cpu.npy"); tc = [[n for n, _ in pp.pick(l, names, thr)] for l in Lc]
kc = np.array([len(set(a) & set(b)) / len(b) for a, b in zip(tp, tc) if b]); print(f"  (for reference: PyTorch keeps {kc.mean()*100:.1f}% of today's CPU tags)")

# D. batch independence
log("section D")
print("\nD. batch independence, fp32 PyTorch")
with torch.no_grad():
    solo = np.concatenate([net(torch.from_numpy(X[i:i+1]).to(dev)).cpu().numpy() for i in range(8)])
    b8 = P[:8]; rev = net(torch.from_numpy(X[:8][::-1].copy()).to(dev)).cpu().numpy()[::-1]
    mix = net(torch.from_numpy(X[[0, 100, 50, 7]]).to(dev)).cpu().numpy()
print("  alone vs in batch of 8: max |diff|", float(np.abs(solo - b8).max()))
print("  batch of 8 vs same 8 reversed: max |diff|", float(np.abs(rev - b8).max()))
print("  photos 0,100,50,7 in one batch vs alone:", float(np.abs(mix - np.concatenate([P[[0]], P[[100]], P[[50]], P[[7]]])).max()))
