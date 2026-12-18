# RAM++ with a variable batch size (a re-export, done in another project)

**Status: planned, not started. Written 2026-12-18.** The work is done outside this repository (Python and PyTorch), in a
separate project. This page is everything that project needs, and what comes back here afterwards. It assumes nothing
about this app.

## 1. Why

PiroVai Moments analyses photos on the graphics card. The card runs **one model call at a time** (DirectML, one global lock
in `Photos.Vision/CardFirst.cs`), and that lock is the bottleneck. Measured 2026-12-18 on an RTX 2070 SUPER, analysing 3
photos at once, on a library of about 27,000 photos:

- The card ran a model for **98 to 100% of the time** (about 160 runs in 10 s, about 62 ms each).
- `nvidia-smi` showed only **58 to 60% GPU utilisation** at the same time: about 40% of each call is overhead (copying to
  and from the card, launching the work), not computing (an inference from the utilisation figure, not measured directly).
  Putting several photos in one call spreads that overhead.
- About **290 ms of card time per photo**, split roughly: **RAM++ 115 ms (about 40%)**, pet detector 58 ms, search
  fingerprint (SigLIP) 32 ms, the two face models about 80 ms (an estimate). At 3.4 photos a second, 27,000 photos take
  about 2.2 hours.

Batching was benchmarked on the models that already allow it (`Photos.Tests/BatchBenchmark.cs`, branch `test/batch-benchmark`):

| Model | 1 photo a call | 4 | 8 | Per photo at 8 |
|---|---|---|---|---|
| SigLIP vision | 32.4 ms | 32.8 | 24.3 | 25% less |
| DINOv2 small | 52.1 ms | 33.8 | 18.8 | 64% less |
| DETR ResNet-50 | 58.4 ms | 59.4 | 42.6 | 27% less |

On the processor, batching gained nothing (cost per photo stayed flat), so the gain is specific to the card. Batching only
those three saves about 8 to 10% of the card's time. **RAM++ is the biggest single cost and cannot be batched today: its
input is fixed at one photo.** That is what this page is about.

The question to answer is: **does RAM++ get cheaper per photo when several photos go through in one call, and by how much?**
The honest unknown: RAM++ is a much larger model than the three above, so its fixed overhead is a smaller share of its
time, and the gain could be small. The first thing to do (section 5) is find out cheaply before polishing anything.

## 2. What exists today

**Lineage of the file the app downloads** (see `Photos.Vision/Models/ram_plus.LICENSE`): the original RAM++ model
(`xinyu1205/recognize-anything`, Apache-2.0) -> an ONNX export by `CannotFindObject/RAM_ONNX` -> an INT8 quantisation by
`anakhiu`, published at `https://huggingface.co/anakhiu/ram-plus-onnx-int8` as `ram_plus_int8.onnx`.

- File: `ram_plus_int8.onnx`, **872,789,856 bytes**, SHA-256
  `44836da6724dcbdd7446632599c190426af96bd47d4457d47d876b019e10f8bd`. Too big for the installer, so the app downloads it
  when the user turns on "Richer tags".
- **Input**: one tensor, name `input`, `float32`, shape **`[1, 3, 384, 384]`** (the batch is fixed at 1).
- **Output**: one tensor, name `output`, `float32`, shape `[1, 4585]`: one **logit** per tag.
- **Tag list**: `ram_tag_list.txt` (4,585 words, one per line, in output order) and `ram_tag_list_threshold.txt` (4,585
  numbers, one per line; typically 0.65). Both come unchanged from the RAM++ project and stay as they are.
- **How the app turns output into tags** (`RamEngine.Pick`): `p = sigmoid(logit)`; a tag is kept when `p > threshold[i]`;
  a threshold of 1 or more switches that tag off; the surest 40 are kept, with their `p` as the score (0 to 1).
- **How the app prepares a photo** (`RamEngine.Analyze`): a plain **squash to 384 x 384** (no crop, no letterbox), bilinear
  sampling, then `(pixel / 255 - mean) / std` with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`,
  laid out channels first (NCHW), RGB order.
- **The app's runtime**: ONNX Runtime with the **DirectML** execution provider (Windows ML 2.5.96 package
  `Microsoft.Windows.AI.MachineLearning`). Session options: `GraphOptimizationLevel = ORT_ENABLE_BASIC` (higher levels
  crashed the app on DirectML with other models), memory pattern off (DirectML requires it), `device_filter = gpu`.
- **Measured today** on the card: 115 ms a photo (matches the app's own log). On the processor: 769 ms with 4 threads,
  1,278 ms with 2.

## 3. What to produce

A new `.onnx` file (or a small set of variants to compare) with:

1. **A variable batch size**: input `[N, 3, 384, 384]`, output `[N, 4585]`, `N` from 1 up to at least 8 (16 if the card's
   memory allows). Keep the names `input` and `output` so the app needs no mapping.
2. **The same answers as today's file**, for the same photo, within a tolerance (section 6). Batched output for photo *i*
   must not depend on the other photos in the batch.
3. **Works on DirectML** at `ORT_ENABLE_BASIC`, with no operators silently falling back to the processor if that can be
   avoided (check this, see section 4).
4. **A licence the app can ship**: the app is sold, so the weights and any conversion must be free for commercial use.
   Everything so far is Apache-2.0. Keep it so, and write down each step's licence.

Do not change the tag list or thresholds, or the model's behaviour. This is a change of shape, not of model.

## 4. How to do it

### 4.1 Get the original and a reference

- Original code and weights: `https://github.com/xinyu1205/recognize-anything` (the RAM++ checkpoint, a Swin-L visual
  encoder plus a text-side tag recogniser, 384 x 384 input). Work out exactly which checkpoint the existing ONNX came from
  (RAM++ with the 4,585-tag list) and **record its file name and hash**.
- Look at `CannotFindObject/RAM_ONNX` for how the first export was done (which function was wrapped, which opset, what was
  baked in as constants). That is the quickest way to see what to change. Note anything that was hard-coded to a batch of 1.
- **Make a reference set first**: pick about 200 varied photos, produce the 384 x 384 input tensors the app would produce
  (section 2), and save the PyTorch logits and today's ONNX logits for each. Everything later is compared to these.

### 4.2 Export

- Write a small wrapper module whose `forward(image)` returns the **logits for all 4,585 tags** (not the thresholded tag
  names the original inference script returns). Everything after the logits (sigmoid, thresholds) stays in the app.
- Export with `torch.onnx.export`, `input_names=["input"]`, `output_names=["output"]`,
  `dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}`. Try opset 17 first, then 18. Try both the classic exporter
  and the newer `dynamo=True` one: they handle Swin differently.
- **Expect trouble in the Swin window attention**: it reshapes and permutes tensors using the batch size, and `.view` calls
  or traced constants can bake in `1`. Symptoms: the export "works" but running with a batch of 4 fails, or silently gives
  wrong answers. Fix by using `-1` for the batch in reshapes, or `reshape` over `view`, and re-export. The text-side tag
  recogniser may have the same issue (any `expand` or `repeat` of the tag embeddings by a constant batch).
- If the tag embeddings or label queries are independent of the photo, make sure they are not recomputed or expanded per
  photo in a way that scales badly with the batch.
- Run the exported model with ONNX Runtime on the processor at batches 1, 2, 4, 8 and compare with PyTorch before doing
  anything else (section 6). Fix shape problems here, not after quantising.

### 4.3 Precision and size: try three, measure all

The current file is **int8** (873 MB). That choice is worth testing, not assuming, because **int8 operators may run poorly
or not at all on DirectML**, which is a plausible reason the card is only 58% busy. Build and compare:

| Variant | Approx. size | Why try it |
|---|---|---|
| **fp16** | about 1.7 GB | Native on RTX cards, usually fastest on the card; larger download |
| **fp32** | about 3.4 GB | The reference; probably too big to ship, but shows how much precision matters |
| **int8** (dynamic, as today) | about 0.9 GB | What ships now; keeps the download small |

For int8: `onnxruntime.quantization.quantize_dynamic` with `weight_type=QuantType.QInt8` first; if answers drift, exclude the
sensitive ops (layer norm, attention softmax paths) with `nodes_to_exclude`, and try per-channel weights. For fp16: convert
with `onnxconverter_common.float16` (keep inputs and outputs `float32` with `keep_io_types=True`, so the app's code does
not change), then check the thresholded tags still match (fp16 logits near a threshold can flip).

Sizes are estimates from the existing file's size and parameter counts: **measure them**.

### 4.4 Check that it really runs on the card

For each variant, run with the DirectML provider and **turn on profiling or the provider's fallback logging** to see whether
any nodes run on the processor (ONNX Runtime logs which provider each node was assigned to at session creation, at
verbose level). A model that "runs on the card" with a few expensive nodes on the processor shows up as a low GPU
utilisation and a call time that does not drop with batch size.

## 5. Order of work, cheapest answer first

1. **Time it before polishing it.** Export fp32 with a dynamic batch, skip quantisation, and time batches 1, 2, 4, 8 on the
   card. If the per-photo time at batch 8 is not clearly below batch 1 (say less than 15% better), stop: RAM++ batching
   is not worth shipping, and the answer is recorded in section 9.
2. If it is: fp16, then int8, and compare size, accuracy and speed (section 7).
3. Validate (section 6) on the reference set, then on a larger one.
4. Pick the variant, write it up, host it (section 8).

## 6. Accuracy checks (the model must stay the same model)

On the reference photos (200 to start, 1,000 for the final check), for each batch size (1, 2, 4, 8, and a batch that mixes
very different photos):

- **Batch independence**: the logits for a photo are the same (to within about 1e-4 in fp32; looser in fp16/int8) whether it
  is alone or in a batch with others. Test with the same photo in different positions.
- **Logit match against today's file**: report max absolute difference and mean absolute difference per tag.
- **Tag-level match, which is what users see**: after the app's rule (sigmoid, per-tag threshold, top 40) compare the tag
  sets with today's file. Report, per photo, the share of today's tags kept, and the number of new tags. Suggested bar: **at
  least 98% of today's tags kept and no more than 1 new tag per photo on average**, and no tag with a score change over 0.05
  on photos where it is near its threshold.
- **Failure cases**: a nearly black photo, a nearly white one, a portrait, a very wide panorama squashed to 384 x 384, and a
  screenshot. These are things the app sends in.

## 7. Speed checks (on a real card, not only the benchmark machine)

Use the existing harness: `Photos.Tests/BatchBenchmark.cs` (branch `test/batch-benchmark`, not merged). It loads a model
the way the app does (DirectML, `ORT_ENABLE_BASIC`, memory pattern off) and times 1, 2, 4 and 8 photos in one call after a
warm-up. Add the new file to it, or replicate its session options in the other project. Record for each variant and batch
size: **ms per call, ms per photo, GPU memory used, and GPU utilisation** (`nvidia-smi --query-gpu=utilization.gpu,memory.used`).

Also record:

- **First-call cost for a new batch size.** In the 2026-12-18 benchmark, a batch of **2** was slower per photo than either 1
  or 4 on three different models. That looks like the card preparing work for a new input shape. If so, the app should use
  **fixed batch sizes** (for example always 8, padding a short last batch with a blank photo and ignoring its output), not
  whatever number of photos happens to be waiting. Confirm this, and say which sizes are fast.
- **Memory.** The card in the measurements has 8 GB, and `nvidia-smi` showed about 4.9 GB in use in total while the app was analysing (that includes other programs, so the app's own share is smaller and was not measured). A
  batch of 8 at 384 x 384 through Swin-L needs more activation memory than a batch of 1: find the **largest batch that fits
  in a card with 6 GB** and in one with 4 GB, and what happens when it does not fit (an error the app can catch and drop to
  a smaller batch, or a crash, which the app's graphics-card safety catch would treat as the card failing).
- **Throughput on the processor** (some PCs have no usable card, and the app falls back to it). Batching did nothing for the
  other three models on the processor, and probably the same here, but confirm the new file is **no slower** at batch 1 than
  today's.

## 8. What to hand back

1. The new `.onnx` file(s) with: file name, size in bytes, SHA-256, input and output names and shapes, opset, precision,
   and which batch sizes were tested.
2. A one-page report with the tables from sections 6 and 7, and a recommendation (which variant, which batch size).
3. The **licence trail**: the original (Apache-2.0), each conversion step's tool and licence, and the licence of the file as
   published. If the new file is published by someone else (like `anakhiu/ram-plus-onnx-int8`), that publisher's repository
   and licence, so `Photos.Vision/Models/ram_plus.LICENSE` can be updated.
4. A place to download it from that stays up: a Hugging Face repository the project controls, or release assets. The app
   downloads it over HTTPS and checks the SHA-256 (`RamModelDownload`), so the address must be stable and the file must not
   change under that hash.

## 9. Findings (to fill in)

| Variant | Size | ms a photo at batch 1 | 4 | 8 | Tags kept vs today | Notes |
|---|---|---|---|---|---|---|
| today's int8 | 873 MB | 115 | n/a | n/a | 100% | fixed batch 1 |
| fp32, dynamic batch | | | | | | |
| fp16 | | | | | | |
| int8 | | | | | | |

Decision: (write here)

## 10. What this app does once the file exists

These are changes **in this repository**, after the file is chosen. A rough guess is a day, plus testing.

- `RamEngine.cs`: new `ModelUrl`, `ModelSha256`, `ModelBytes`, `ModelFileName`; a method that takes **several** photos and
  returns one tag list for each (builds one `[N, 3, 384, 384]` tensor, one `session.Run`, splits `[N, 4585]` back up).
  Warm-up with the batch size it will use.
- `Photos.Vision/Faces/FaceScanner.cs`: photos are analysed one set of models per photo (`Process`, `Analyse`, `Save`); RAM++
  has to be fed a batch, so photos must be gathered, run through RAM++ together, then saved. That interacts with the "3
  photos at once" arrangement and with the lock in `CardFirst` (one lock per call is fine; a batch is one call).
- Handling a failed or too-large batch: catch the error, retry smaller, and never let it count as the card crashing.
- `RamEngine.Version` / `Model` (stored with every photo's tags): **keep them if the answers match closely** (section 6), so
  nothing is tagged again. Bumping them re-tags every photo in every user's library, hours of work. Only bump if the
  answers differ enough to matter, and say so in the release notes.
- `RamModelDownload`: users who already have the old 873 MB file need a path to the new one (download again, delete the old
  one). Tell them what is happening: it is a large download.
- Tests: the existing `RamTagsTests` cover thresholding and merging and need no change; add one that a batch gives the same
  tags as the same photos one at a time (using a small stand-in model, as the other engine tests do, because the real file
  is too big to ship in tests).
- Third-party notices: update `ram_plus.LICENSE` and the notices page with the new file's lineage.

## 11. Other things worth trying while the model is open

- **Move the model, not only the batch.** RAM++ costs 115 ms a photo on the card and 769 ms on four processor threads.
  Running it on the processor beside the card would take it out of the card's queue (about 40% of the card's time) but
  needs about 10 of a 16-thread processor to keep up, which would make the PC sluggish while it works. Not recommended
  unless the PC is idle; noted so it is not forgotten.
- **A smaller input.** RAM++ was trained at 384 x 384. Do not try a smaller size without checking the tag-level match: tags
  for small things (a ring, a cat in the distance) will go first.
- **Skipping RAM++ where the other models already know.** Not a model question, but a cheaper win than any of the above for
  some libraries (for example, screenshots and documents).
