"""Upload one file to a PRIVATE Hugging Face model repo and verify it afterwards. Token comes from the HF_TOKEN env var (never printed).
python src/hf_upload.py --file models/c17b/ram_fp32_dyn.onnx --repo-name ram-plus-batch --path-in-repo ram_fp32_dyn.onnx --note "..." """
import argparse, hashlib, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from log import log
from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--file", required=True); ap.add_argument("--repo-name", required=True)
ap.add_argument("--path-in-repo", required=True); ap.add_argument("--note", default="")
a = ap.parse_args()
tok = os.environ.get("HF_TOKEN"); assert tok, "HF_TOKEN not set"
api = HfApi(token=tok)
user = api.whoami()["name"]; repo = f"{user}/{a.repo_name}"
log(f"signed in as {user}; repo {repo} (private)")
api.create_repo(repo, private=True, exist_ok=True, repo_type="model")
log("hashing local file")
h = hashlib.sha256()
with open(a.file, "rb") as f:
    for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
local = h.hexdigest(); size = os.path.getsize(a.file); log(f"local {size} bytes sha256 {local}")
t = time.time(); log("uploading")
api.upload_file(path_or_fileobj=a.file, path_in_repo=a.path_in_repo, repo_id=repo, repo_type="model", commit_message=f"Add {a.path_in_repo}")
log(f"uploaded in {time.time()-t:.0f}s; verifying on the hub")
info = api.model_info(repo, files_metadata=True)
for sb in info.siblings:
    if sb.rfilename == a.path_in_repo:
        remote = (sb.lfs.sha256 if sb.lfs else None); print(f"remote size {sb.size} bytes, lfs sha256 {remote}")
        print("MATCH" if remote == local and sb.size == size else "MISMATCH")
print("private:", info.private, "| repo:", repo, "| commit:", info.sha)
