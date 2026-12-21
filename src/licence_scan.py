"""Print licence metadata for installed packages and for Hugging Face model repos. Read-only.
python src/licence_scan.py [--hf repo1,repo2]   (HF lookups need network; on the pod HF_TOKEN is used if set, never printed)"""
import argparse, importlib.metadata as md, os, re
ap = argparse.ArgumentParser(); ap.add_argument("--hf", default=""); ap.add_argument("--pkgs", default="")
a = ap.parse_args()
pk = a.pkgs.split(",") if a.pkgs else ["torch","onnx","onnxscript","onnxruntime","onnxruntime-directml","onnxconverter-common","numpy","Pillow","pillow-heif","huggingface_hub","transformers","timm","fairscale","scipy"]
print("PACKAGES (name version | License field | License classifiers)")
for n in pk:
    try:
        m = md.metadata(n); v = md.version(n)
        lic = (m.get("License-Expression") or m.get("License") or "").strip().splitlines()[0][:60] if (m.get("License-Expression") or m.get("License")) else ""
        cl = [c.split("::")[-1].strip() for c in (m.get_all("Classifier") or []) if c.startswith("License ::")]
        print(f"  {n} {v} | {lic or '-'} | {', '.join(cl) or '-'}")
    except md.PackageNotFoundError: print(f"  {n}: not installed here")
if a.hf:
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    print("\nHUGGING FACE REPOS")
    for r in a.hf.split(","):
        try:
            i = api.model_info(r); lic = [t for t in i.tags if t.startswith("license")]
            files = [s.rfilename for s in i.siblings]
            print(f"  {r}: license tags {lic or '-'}; card license {getattr(i.card_data,'license',None)}; files {files[:8]}; last modified {i.last_modified:%Y-%m-%d}")
            for f in files:
                if re.match(r"(LICEN[CS]E|NOTICE)", f, re.I):
                    t = open(hf_hub_download(r, f), encoding="utf-8", errors="replace").read(400).strip().replace("\n", " ")
                    print(f"     {f}: {t[:300]}")
        except Exception as e: print(f"  {r}: ERROR {type(e).__name__}: {str(e)[:150]}")
