# Starter outline for the RAM++ batch re-export project (for Claude Code in VS Code)

**Written 2026-12-18.** Copy this page (and `ram-batch-reexport.md`, the full brief) into the new project's folder, open the folder
in VS Code, start Claude Code, and paste the "First message" at the end. The brief explains **why** and what "done" means; this page
is the **working layout and order of work** so the first hour is spent doing, not planning.

Things marked **(verify)** are from memory of the upstream projects and may have moved: check them against the repository or
package page before relying on them.

## 1. The project in one paragraph

Take the RAM++ image-tagging model (Apache-2.0, `xinyu1205/recognize-anything`) and produce an ONNX file whose input is
`[N, 3, 384, 384]` and output `[N, 4585]` (logits), instead of today's fixed `N = 1`, with the same answers as the current
file, and measure whether several photos per call are cheaper per photo on a Windows graphics card (DirectML). Deliver the
file(s), hashes, a report and the licence trail. Nothing here touches the PiroVai app until the file is chosen.

## 2. Machine and tools

- **Windows 11, an NVIDIA card** (the measurements were on an RTX 2070 SUPER, 8 GB). DirectML is what the app uses, so time on
  DirectML, not CUDA.
- **Python 3.10 or 3.11** (check which the upstream project and PyTorch support; **verify**). A virtual environment per purpose:
  - `.venv-export`: PyTorch, `onnx`, `onnxscript`, `onnxruntime` (the CPU build), `onnxconverter-common`, `numpy`, `Pillow`,
    `timm`, and whatever the RAM++ repository's `requirements.txt` lists.
  - `.venv-gpu`: `onnxruntime-directml`, `numpy`, `Pillow`. **Keep this separate: the CPU and DirectML builds of ONNX Runtime
    must not be installed in the same environment**, and the DirectML one is what must be timed.
- Disk: about 20 GB free (original weights, fp32, fp16 and int8 copies, reference outputs).
- Git for the project, **but never commit weights or photos** (section 4).

## 3. Suggested layout

```
ram-batch/
  CLAUDE.md                  <- rules for Claude Code (section 5)
  README.md                  <- how to reproduce each result
  brief/ram-batch-reexport.md   <- the full brief from the PiroVai repo
  requirements-export.txt    requirements-gpu.txt
  src/
    ram_wrapper.py           <- module returning logits [N, 4585] from [N, 3, 384, 384]
    preprocess.py            <- the app's preprocessing, exactly (below)
    export_onnx.py           <- export, dynamic batch, opset as an argument
    quantize.py              <- fp16 and int8 variants
    make_reference.py        <- reference inputs + PyTorch logits + today's ONNX logits
    compare.py               <- logits and tag-level comparison, batch independence
    bench_gpu.py             <- DirectML timing at batch 1, 2, 4, 8, 16
    inspect_nodes.py         <- which provider each node ran on, fallbacks
  data/                      <- git-ignored: photos, .npy tensors, results
  models/                    <- git-ignored: .pth, .onnx files
  results/                   <- committed: small CSV/markdown tables only
  vendor/recognize-anything/ <- git clone of the upstream project (pinned commit)
```

`.gitignore` must exclude `data/`, `models/`, `*.onnx`, `*.pth`, `*.npy`, `.venv*`.

## 4. Data and privacy

The reference photos are somebody's own pictures. Use **a folder of about 200 varied photos supplied by the PiroVai owner**
(people, pets, food, landscapes, screenshots, documents, portraits, panoramas, a near-black and a near-white one). Keep them
under `data/photos/`, **never commit or upload them**, and refer to them in reports by index only, not by content or file name.
Only small result tables go in `results/`.

## 5. `CLAUDE.md` for the new project (paste as is, then edit)

```markdown
# RAM++ batch re-export

Goal: an ONNX RAM++ model with a variable batch size, same answers as the existing file, measured on DirectML.
Full brief: brief/ram-batch-reexport.md. Read it before changing anything.

## Rules
- Small steps. One script, run it, show the output, then the next. Say what failed, with the output.
- Never commit weights (.pth, .onnx), photos or .npy files. Record file name, size and SHA-256 of every model you produce.
- Time ONLY on onnxruntime-directml (.venv-gpu), never on CUDA or the CPU build. The CPU build is for correctness checks.
- The app's preprocessing is fixed (src/preprocess.py): do not "improve" it.
- Do not change the tag list or thresholds. Output is raw logits, input and output names are `input` and `output`.
- If a result is a surprise (a batch is slower, tags differ), report it as it is; do not tune until it looks good.
- Check a licence before using any weights or converter that is not Apache-2.0 or MIT, and write it down in results/licences.md.

## Commands
- Export: .venv-export\Scripts\python src/export_onnx.py --opset 17 --out models/ram_fp32_dyn.onnx
- Compare: .venv-export\Scripts\python src/compare.py --model models/ram_fp32_dyn.onnx
- Time on the card: .venv-gpu\Scripts\python src/bench_gpu.py --model models/ram_fp32_dyn.onnx
```

## 6. Fixed facts to code against (from the PiroVai app)

- Existing file: `ram_plus_int8.onnx`, 872,789,856 bytes, SHA-256
  `44836da6724dcbdd7446632599c190426af96bd47d4457d47d876b019e10f8bd`, from
  `https://huggingface.co/anakhiu/ram-plus-onnx-int8/resolve/main/ram_plus_int8.onnx`. Input `input` `[1,3,384,384]` float32,
  output `output` `[1,4585]` float32 logits.
- Tag list `ram_tag_list.txt` (4,585 lines) and `ram_tag_list_threshold.txt` (4,585 lines): in the PiroVai repository at
  `Photos.Vision/Models/`. Copy both unchanged into `data/`.
- **Preprocessing (must match exactly):** open the photo, convert to RGB, **resize (squash) to 384 x 384 with bilinear
  sampling**, no crop, no letterbox; `x = pixel / 255`; `x = (x - mean) / std` with mean `[0.485, 0.456, 0.406]`, std
  `[0.229, 0.224, 0.225]`; layout NCHW. (The app samples bilinearly at pixel centres, `(x + 0.5) * scale - 0.5`; using a standard
  bilinear resize in Pillow or OpenCV may differ in the last digits: say which you used, and the effect on tags.)
- **Tag rule:** `p = sigmoid(logit)`; keep a tag when `p > threshold[i]`; a threshold of 1 or more switches it off; keep the
  surest 40; the score is `p`.
- **Session options the app uses on DirectML:** `graph_optimization_level = ORT_ENABLE_BASIC`, memory pattern **off**, provider
  `DML` with `device_filter=gpu` and `performance_preference=high_performance`. In Python:
  `so = ort.SessionOptions(); so.enable_mem_pattern = False; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC`
  and `providers=["DmlExecutionProvider"]` **(verify the option names for your onnxruntime-directml version)**.
- **Measured baseline** (RTX 2070 SUPER, DirectML): today's int8 file takes **115 ms a photo** at batch 1; on the processor
  769 ms (4 threads) and 1,278 ms (2 threads). Timing method: 3 warm-up calls, then the mean of 6 to 12 timed calls.

## 7. Order of work

1. **Environment and baseline (about an hour).** Create both venvs. Download today's ONNX file and check its hash. Write
   `preprocess.py`. Run today's file on 5 photos on the CPU build and on DirectML; confirm 115 ms a photo on the card and that
   tags look right. *If this does not reproduce, stop and find out why before anything else.*
2. **Reference set (about an hour).** `make_reference.py`: 200 photos -> input tensors (`data/inputs.npy`, `[200,3,384,384]`),
   today's ONNX logits (`data/logits_today.npy`) and the tag sets.
3. **Get the original model running in PyTorch.** Clone `https://github.com/xinyu1205/recognize-anything` at a pinned commit;
   download the RAM++ checkpoint, likely `ram_plus_swin_large_14m.pth` from the `xinyu1205/recognize-anything-plus-model`
   Hugging Face repository **(verify the name)**. Run its own inference on 5 photos. Then write `ram_wrapper.py` returning the
   **logits** for `[N,3,384,384]` and check them against `logits_today.npy` (loosely: today's file is int8, so expect small
   differences, not equality). *This is where to find what the upstream code does with the batch.*
4. **Export fp32 with a dynamic batch** (`export_onnx.py`). Try opset 17 then 18 and the classic exporter then `dynamo=True`.
   For each, run on the CPU build at batch 1, 2, 4, 8 and check `compare.py` (batch independence first). Fix batch-size
   problems here (section 4.2 of the brief).
5. **The cheap answer.** Time the fp32 dynamic file on DirectML at batch 1, 2, 4, 8 (`bench_gpu.py`). **If batch 8 is not at
   least 15% cheaper per photo than batch 1, write that down in results and stop.** Report to the PiroVai owner before
   spending time on quantising.
6. **If it is worth it:** `quantize.py` for fp16 (`keep_io_types=True`) and int8, then `compare.py` on all 200 photos
   (tag-level bar in the brief, section 6) and `bench_gpu.py` and `inspect_nodes.py` on each.
7. **Larger check** on 1,000 photos for the chosen variant. Memory limits: find the largest batch that fits in 6 GB and 4 GB.
8. **Hand back** (section 8 of the brief): file, size, SHA-256, report, licence trail, a download address.

## 8. What each script should print (so results are comparable)

- `bench_gpu.py`: one table per model, rows = batch size, columns = `ms/call`, `ms/photo`, `GPU memory MB`, `GPU util %`
  (call `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader` while the timed loop runs). Same warm-up as
  the app's benchmark: 3 calls, then the mean of 12.
- `compare.py`: per batch size, max and mean absolute logit difference vs today's file and vs PyTorch; per photo, the share of
  today's tags kept and the count of new tags; the 10 photos with the worst agreement (index only).
- `inspect_nodes.py`: how many nodes ran on `DmlExecutionProvider` and on `CPUExecutionProvider`, and the heaviest ones on
  the processor.

## 9. Likely problems, and where to look

- **Export works, but a batch of 4 fails or gives different answers per photo:** a `view`/`reshape` or `expand` baked a
  batch of 1 into the graph (Swin window partition and the cross-attention in the tag recogniser are the likely places). Use
  `-1` or `x.shape[0]` in the wrapper; compare node shapes with Netron.
- **fp16 flips tags near a threshold:** compare at tag level (not only logits). Keep softmax and layer-norm paths in
  float32 if needed (`op_block_list`).
- **DirectML refuses or falls back:** run `inspect_nodes.py`; try opset 17 vs 18; try `ORT_ENABLE_BASIC` (the app cannot use
  higher levels because they crashed it with other models).
- **A batch of 2 is slower than 1 and 4** (seen on three other models): probably first-call preparation for a new shape. Time
  with more warm-up for each batch size, and report both the first call and the steady state.
- **Out of memory at a large batch:** find the limit and report it; do not hide it with a smaller test.

## 10. Definition of done

A folder `results/` with: the comparison tables (accuracy and speed) for each variant; a recommendation; the file(s) hashed;
the licence trail; and a plain statement of whether batching RAM++ is worth shipping, with the numbers that support it. A
"not worth it" result is a complete answer.

## First message to paste into Claude Code

> Read `CLAUDE.md` and `brief/ram-batch-reexport.md`, then `ram-batch-reexport-project-outline.md` (section 7 is the order of
> work). Set up the project layout from section 3 with both virtual environments, write `.gitignore`, then do step 1:
> download today's ONNX file, verify its SHA-256, write `src/preprocess.py` exactly as section 6 describes, and run the file
> on 5 photos from `data/photos/` on the CPU and on DirectML. Show me the timings and the tags it finds. Do not move on to
> step 2 until I have seen that. Ask me before downloading anything over 1 GB, and before installing anything outside the two
> virtual environments.
