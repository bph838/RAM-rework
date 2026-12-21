# RAM++ batch re-export: status and next steps

Brief: `brief/ram-batch-reexport.md`. Order of work: `brief/ram-batch-reexport-project-outline.md` section 7. Rules: `CLAUDE.md`.
Last updated 2026-12-21.

## Done

- **Tools (local).** `.venv-gpu` (onnxruntime-directml 1.24.4) and `.venv-export` (onnxruntime 1.32.0 CPU, onnx, onnxscript,
  onnxconverter-common, numpy, Pillow, pillow-heif). `.gitignore` excludes data, models, weights, tensors, venvs and `vendor/`.
- **Steps 1-2 (local).** Today's int8 file verified (SHA-256 `44836da6...10f8bd`). Reference set rebuilt on 2026-12-21 from the CURRENT
  (recompressed, renumbered) photos: the 2026-12-18 set was made from the originals and no longer matched (kept in `data/old_2026-12-18/`).
  200 photos, none skipped. DirectML 119 ms/photo, CPU (8 threads) 861 ms/photo. CPU keeps 97.8% of DirectML's tags (0.29 new/photo).
- **Photos are in a private S3 bucket**: `s3://pirovai-ram-photos`, eu-west-2, AWS profile `pirovai` (account 633764557526; the `default`
  profile is a different account, never use it here). The bucket holds the 200 photos only (`photos/001.jpg`...). `rename_map.csv` was
  deleted from it. Pods pull them with `pod/pull_from_s3.sh` (read-only key in the pod's environment) and rebuild `data/inputs.npy`;
  the rebuilt tensor hash matches the local one (`9ce353bdfc99d1c9`).
- **RunPod pod** (RTX 4090 24 GB, Python 3.12, torch 2.13): packages in `/workspace/venv`, checkpoint and today's int8 file in `models/`.
  SSH key `~/.ssh/ram_runpod`. The pod's IP/port change when it restarts (editing env vars restarts it). Secrets: AWS read-only keys and
  `HF_TOKEN` live in the pod's environment only. Run jobs with `pod/run_logged.sh <name> <cmd>` (log in `logs/<name>.log`).
- **Step 3 (PyTorch).** `RamLogits` matches upstream's arithmetic (max diff 3.8e-6); batch independence in fp32 ~1.7e-5.
  fp32 PyTorch vs today's int8 (DirectML), 200 photos: logits mean diff 0.060, max 2.2; keeps **96.6%** of today's tags, **1.14** new/photo.
  This is below the brief's bar (98%, <=1 new) for the TRUE fp32 model, so the gap is today's int8 quantisation. Report both
  references (today's DML file and fp32 PyTorch) in the final tables.
- **Step 4 (export).** First export (traced at batch 2) was right only at batch 2: upstream `window_reverse` does `int(windows.shape[0]/...)`,
  which baked the batch into 48 Reshapes. Fixed by patching `window_reverse` in `src/ram_wrapper.py`. Fixed file `models/c17b/ram_fp32_dyn.onnx`:
  1,850,348,960 bytes, SHA-256 `51097a64677aede0502073ab376314caf85be8a91da3fa8e603743533494f7d1` (more in `results/models.md`).
  8 photos, CPU build, batches 1/2/4/8: exact against PyTorch, batch independence 5.7e-6, same photo at 4 positions: spread 0.
  Uploaded to the private Hugging Face repo `BPHoops/ram-plus-batch` (hash verified).

## Step 4 result: 200 photos, CPU build (finished 14:02)

Batches 1, 4, 8: max logit diff vs PyTorch 0.0002, 100% of tags identical, batch independence 1.24e-5, same photo at 4 positions: spread 0,
mixed batch of 6 extreme photos: 2.3e-6. Vs today's int8 file: 96.57% of tags kept, 1.14 new/photo (the int8 gap, as in step 3). Tables in
`results/accuracy_c17b.md`. The model card on Hugging Face was updated to match.

## Step 5-6 results (2026-12-21)

- **Speed on the RTX 2070 SUPER (DirectML), ms/photo, 3 runs each** (`results/speed_fp32_dyn.md`): today's int8 117.6 at batch 1; fp32 107.8 / 105.6 / 90.5
  at batch 1 / 4 / 8 (batch 8 is 16.1% cheaper than batch 1, batch 2 is 30% slower); **fp16 61.6 / 68.2 / 53.8** (batch 8 only 12.7% cheaper than batch 1, batch 4 is 11% slower,
  batch 2 is 58% slower). fp16 is the big win (-48% vs today at batch 1); batching adds little on top. fp16 peak card memory 3.8 GB at batch 8 (fp32 6.8 GB).
- Folding the shape plumbing (885 CPU nodes -> 14) gave identical answers and no speed gain: not shipped. Today's int8 file is one DML node; the fp32 export has 1,358.
- **fp16 accuracy** (`results/accuracy_fp16.md`): 99.97% of fp32 PyTorch's tags on 200 photos; batch independence 7.8e-3 (looser than fp32, expected).
  Against today's int8 file: 96.57% kept, 1.15 new/photo, the same as fp32 (today's int8 file is the source of that gap).
- **CPU fallback**: fp16 is 37% SLOWER than today's int8 (1,538 vs 1,124 ms/photo, 4 threads); fp32 matches int8 (1,138). A no-GPU PC should not get the fp16 file.
- Hugging Face (private): `BPHoops/ram-plus-batch` (fp32) and `BPHoops/ram-plus-batch-fp16`, both with model cards and hash-verified files.

## To do next

1. (done) 200-photo result in `results/accuracy_c17b.md`.
2. **Step 5, the cheap answer (local, DirectML):** pending, the user said to carry on with the pod first. Needs the 1.85 GB file here
   (ask first; Hugging Face login needed) and `src/bench_gpu.py` (3 warm-up calls, mean of 12; batch 1, 2, 4, 8; nvidia-smi memory and
   utilisation). If batch 8 is not at least 15% cheaper per photo than batch 1, record that and stop.
3. Only if worth it: fp16 (`keep_io_types=True`) and int8 variants (`src/quantize.py` does not exist yet), `inspect_nodes.py`, 1,000-photo check,
   memory limits at 6 GB and 4 GB, licence trail in `results/licences.md` (not written yet), hand-back per brief section 8.

## Decisions

- **1,000-photo final check: skipped (2026-12-21, by the user).** Needs 800 more of the owner's photos. All accuracy figures are on the 200-photo reference set
  (fp16: 200 photos at batch 8, 40 photos at batches 1 and 8, 16 photos on DirectML). Failure cases are covered only by pixel statistics, not by photo type.

## Open points

- Step 1 CPU time (~1,027 ms vs the brief's 769 ms) is unexplained; the later CPU run gives 861 ms.
- Preprocessing is not verified against the app's real tensors (Pillow vs the Windows decoder).
- The brief estimated the fp32 file at 3.4 GB; measured 1.85 GB.
- opset 18 and `dynamo=True` exporters are untried (the classic exporter at opset 17 works).
- Out-of-memory behaviour (what happens when a batch does not fit) is untested; see `results/memory_limits.md`.
- `results/licences.md` is not written; tool licences on the model cards (PyTorch, ONNX) were written from memory and need confirming.
- Nothing is pushed to a remote.
