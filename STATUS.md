# RAM++ batch re-export: status and next steps

Written 2026-12-18. Brief: `brief/ram-batch-reexport.md`. Order of work: `brief/ram-batch-reexport-project-outline.md` section 7.
Rules for Claude: `CLAUDE.md`.

## Done (steps 1 and 2, all local)

- **Layout and tools.** `.venv-gpu` (onnxruntime-directml 1.24.4, DirectML available) and `.venv-export` (onnxruntime 1.32.0 CPU,
  onnx, onnxscript, onnxconverter-common, numpy, Pillow, pillow-heif). `.gitignore` excludes `data/`, `models/`, `*.onnx`, `*.pth`,
  `*.npy`, `.venv*/`, `vendor/`. `CLAUDE.md` did not exist; it was created from outline section 5 plus RunPod rules.
- **Today's file verified.** `models/ram_plus_int8.onnx`, 872,789,856 bytes, SHA-256 `44836da6...10f8bd` (matches the brief). The user
  copied it in; nothing was downloaded.
- **`src/preprocess.py`** ports the app's code exactly (`RamEngine.Analyze` + `RgbImage.Sample`): decode upright, longest edge <= 1600,
  then bilinear sampling at pixel centres, no antialiasing, outside the image = 0, then ImageNet mean/std, NCHW. Known gap: the app
  decodes with the Windows decoder, we use Pillow, so the last digits may differ. Not verified against the app's real tensors.
- **Step 1 result (5 photos, batch 1, today's int8 file):**
  - DirectML (RTX 2070 SUPER): **118 ms/photo** (brief: 115). Reproduces.
  - CPU, 4 threads: ~1,027 ms (brief: 769). Slower; different onnxruntime and thread setup, few repeats. Not investigated.
  - Tags looked right (gorilla, grass, enclosure...), small CPU/DirectML score differences.
- **Step 2 reference set (200 photos, none skipped):** `data/inputs.npy` `[200,3,384,384]` (354 MB), `data/logits_today_dml.npy`,
  `data/logits_today_cpu.npy`, `data/tags_today_*.json`, `data/photo_order.json`. DirectML: 119 ms/photo. CPU (8 threads): 845 ms/photo.
  Tags per photo: mean 12.3, min 5, max 23.
- **Provider noise in today's file (important):** CPU vs DirectML logits differ by mean 0.017, max 1.08. CPU keeps **97.4%** of
  DirectML's tags on average (worst photo 40%), with 0.27 new tags per photo. That is below the brief's 98% bar for the same model,
  so judge new files against the **DirectML** logits (what the app uses) and report CPU-vs-DirectML separately for every variant.
- **Pod scripts written, never run:** `pod/setup_pod.sh`, `pod/push_to_pod.sh`, `pod/pull_results.sh`, `src/ram_wrapper.py`,
  `src/export_onnx.py`, `src/compare.py`. Syntax checked only.
- Upstream RAM++ pinned at `xinyu1205/recognize-anything` commit `7cb804a8609e9f4b1a50b7f31436d2df40bb9481`. Its `generate_tag` has a
  per-photo Python loop that would bake the batch size into an export; `ram_wrapper.py` replaces it with one `einsum`.

## Why remote

The user's internet is slow. Downloads, export and quantisation run on a RunPod pod. RunPod is Linux + CUDA, so it is for
correctness only; **DirectML timing must be done locally** on the RTX 2070 SUPER. Photos never leave this machine (only `.npy`
tensors go up). Models travel via Hugging Face (user account: BPHoops).

## To do next

1. **Start a RunPod pod:** PyTorch template, GPU with 24 GB or more, about 50 GB disk, SSH enabled. Note the IP, port and key.
2. **Send scripts and small reference files, then pull photos from S3:** locally `POD_HOST=<ip> POD_PORT=<port> POD_KEY=<keyfile> bash pod/push_to_pod.sh`
   (scripts, tag lists, today's logits/tags; ~8 MB). On the pod set `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` (read-only user) and run
   `bash pod/pull_from_s3.sh`: it syncs the 200 photos from `s3://pirovai-ram-photos` and rebuilds `data/inputs.npy`. Compare its SHA-256 with the
   local file's; a mismatch means the pod decodes slightly differently. The bucket holds photos only.
3. **On the pod:** `cd /workspace/ram-batch && bash pod/setup_pod.sh`. It installs packages, clones upstream at the pinned commit,
   downloads the RAM++ checkpoint (repo name `xinyu1205/recognize-anything-plus-model` is from memory, may need correcting) and today's
   int8 file, and checks its hash. Expect small fixes: pinned `transformers==4.38.2` / `timm==0.4.12` may clash with the pod's torch.
4. **Step 3, PyTorch:** run upstream's own `inference_ram_plus.py` on a few photos, then load `src/ram_wrapper.py` on 5 photos and
   compare its logits loosely with `data/logits_today_dml.npy` (today's file is int8, so small differences are expected). Check
   `RamLogits` against `upstream_logits` (`compare.py --pt` does this once an ONNX exists; use `--model models/ram_plus_int8.onnx`
   at `--batches 1` as a stand-in). Record the checkpoint's file name and SHA-256.
5. **Step 4, export fp32 dynamic batch:** `python src/export_onnx.py --opset 17 --exporter classic --out models/ram_fp32_dyn.onnx`;
   then opset 18 and `--exporter dynamo`. For each: `python src/compare.py --model <file> --pt`. Batch independence first.
6. **Step 5, the cheap answer (local, DirectML):** needs the fp32 dynamic file (~3.4 GB) on this machine, so push it to a private
   Hugging Face repo from the pod (set `HF_TOKEN` in the pod's environment; never paste it in chat) and download it here. Write
   `src/bench_gpu.py` (3 warm-up calls, mean of 12; batch 1, 2, 4, 8; also `nvidia-smi` memory and utilisation). **If batch 8 is not
   at least 15% cheaper per photo than batch 1, record that in `results/` and stop.** Ask the user before downloading anything over 1 GB.
7. **Only if worth it:** fp16 (`keep_io_types=True`) and int8 variants, `inspect_nodes.py`, 1,000-photo check, memory limits at 6 GB
   and 4 GB, licence trail in `results/licences.md`, hand back per brief section 8. A public Hugging Face repo with a
   commit-pinned URL is what the app needs (it downloads over plain HTTPS and checks the SHA-256).

## Open points

- Step 1 CPU time (~1,027 ms vs the brief's 769 ms) is unexplained.
- Preprocessing is not verified against the app's real tensors.
- `bench_gpu.py`, `inspect_nodes.py` and `quantize.py` do not exist yet.
- Nothing is committed. `git status` shows new untracked files.
