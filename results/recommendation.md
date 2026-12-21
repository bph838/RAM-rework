# RAM++ with a variable batch size: results and recommendation

2026-12-21. All speed numbers: RTX 2070 SUPER, DirectML, the app's session options, 3 runs each. All accuracy numbers: the 200-photo reference set.
Details and raw files are in this folder; every file named here has its size and SHA-256 in `models.md`.

## The answer

**Ship the fp16 model, and use it at batch 1 first.** The big gain is fp16, not batching.

| ms per photo on the card | batch 1 | batch 2 | batch 4 | batch 8 | batch 8 vs batch 1 |
|---|---|---|---|---|---|
| Today's int8 file (873 MB) | 117.6 | n/a | n/a | n/a | n/a |
| fp32, new export (1.85 GB) | 107.8 | 140.5 (30% slower) | 105.6 | 90.5 | 16.1% cheaper |
| **fp16, new export (926 MB)** | **61.6** | 97.3 (58% slower) | 68.2 (11% slower) | **53.8** | 12.7% cheaper |

- **fp16 at batch 1 is 48% cheaper per photo than today's file** (61.6 vs 117.6 ms), with no change to how the app calls the model: same input/output names, same
  preprocessing, same thresholds, and the file is about the same size as today's (926 MB vs 873 MB).
- With RAM++ at about 40% of the card's time per photo (about 115 of 290 ms, from the brief), fp16 at batch 1 saves roughly **19% of total card time**. Batch 8 on top of
  that saves another 8 ms a photo, about 3% of the total.
- **Batching alone does help:** fp32 at batch 8 is 16.1% cheaper than at batch 1 (just over the brief's 15% bar). In fp16 the gain is 12.7%, under the bar,
  because fp16 already removed most of the cost. Only batch sizes 1 and 8 are worth using: batch 2 is much slower and batch 4 barely helps (fp16: slower than batch 1).
- Why batch 8 is not worth a re-architecture by itself: it needs `FaceScanner` to gather photos, run them together and then save. About 3% of total card time does not pay for that.
  If the app batches the other three models anyway (the brief measured 8 to 10% for those), adding RAM++ at batch 8 then comes almost free.

## Same answers?

| Comparison | Result |
|---|---|
| Export vs the original PyTorch model, fp32, 200 photos, batches 1/4/8 | max logit diff 0.0002, 100% of tags identical, 0 new |
| Batch independence, fp32 | 1.2e-5 (brief's bar: 1e-4) |
| fp16 vs original PyTorch model, 200 photos, batch 8 | 99.97% of tags kept (worst photo 94.4%), 0.01 new per photo |
| Batch independence, fp16 (40 photos, batch 8 vs batch 1) | 7.8e-3; no tag changed (looser than fp32, allowed for fp16) |
| fp16 vs today's int8 file, 200 photos | **96.57% of today's tags kept (worst photo 66.7%), 1.15 new per photo** |
| fp32 vs today's int8 file, 200 photos | 96.57% kept, 1.14 new per photo (same) |
| Today's int8 file, CPU vs DirectML (same file, different provider) | 97.8% kept, 0.29 new per photo |

The brief's bar for tag agreement with today's file is at least 98% kept and at most 1 new tag per photo. fp16 (and fp32) miss it, at 96.57% and 1.15. But fp16 matches
the **original** model almost perfectly, and the original model itself, at fp32, shows the same 96.57%. So the gap comes from today's int8 file being slightly off
from the true model, not from our export. For scale, today's own file already varies by about 2% of its tags between the CPU and the card.

## Decisions that are yours

1. **Re-tag every library or not?** (`RamEngine.Version` / `Model`.) The tags differ from today's by about 3.4% (roughly one tag per photo, mostly marginal ones near their thresholds).
   Bumping the version re-tags every photo in every library (hours). My recommendation is to **not bump it**: the difference is small and of the same kind as the CPU/card
   difference the app already tolerates. The cost is a mixed library, with older photos tagged by int8 and newer ones by fp16. If you want exact consistency, bump it and say so in the release notes.
2. **What do PCs without a usable graphics card get?** On the CPU (4 threads, this PC), fp16 is **slower than today's file: 1,538 ms vs 1,124 ms a photo (37% slower)**. fp32 is the
   same as int8 (1,138 ms) but 1.85 GB. So **fp16 should not be the fallback**. The simplest rule: card users download the fp16 file, and PCs without a card keep today's int8 file. That
   puts a second model choice in the "Richer tags" download. (The CPU timing here is indicative; it used the CPU provider of the DirectML build, since the project rules put timing on the card.)
3. **Batch 8 later?** Only if the other models are batched too (see above). Use fixed sizes (1 or 8, padding a short last batch), never 2.

## What the app needs to change (small, for fp16 at batch 1)

`RamEngine`: new `ModelUrl`, `ModelSha256` (`287a2e25ee284c7d9356f11108c719f560877fb335df044f86b2cb97886ffbc2`), `ModelBytes` (926,004,138), `ModelFileName`. Same session options
(`ORT_ENABLE_BASIC`, memory pattern off, DirectML, `device_filter = gpu`); tested only with these. `RamModelDownload`: users with the old file need a path to the new one (a large
download). Update `ram_plus.LICENSE` and the notices page (see `licences.md`).

## Video memory (own process, measured on the 8 GB card; 6 GB and 4 GB cards calculated, not tested)

fp16 needs about 900 MB plus 200 MB per photo in the batch: **1.1 GB at batch 1, 2.6 GB at batch 8, 4.2 GB at batch 16.** On a 6 GB card batch 8 fits easily; on a 4 GB card batch 4 or
1 (batch 8 only just). fp32 needs about twice that. The app should check free video memory before choosing a size. **What happens when a batch does not fit has not been tested.**

## Where the files are

Private Hugging Face repos, hash-verified: `BPHoops/ram-plus-batch-fp16` (the file to ship; pin the commit `cac45cd0c28a2a28ab5fa0dece489aee0e36fbc3` in the download URL) and
`BPHoops/ram-plus-batch` (fp32, the reference). **The app needs a public address that does not change under its hash:** make the fp16 repo public, or publish the file as a release asset.
Licences: everything found is Apache-2.0, MIT or BSD (`licences.md`). The model card in each repo describes how the file was made.

## What this does not cover

- **One PC, one card** (RTX 2070 SUPER). fp16 on AMD and Intel cards through DirectML is untested; I would keep the int8 file as a fallback for them too.
- **200 photos only.** The 1,000-photo check was skipped. Failure cases were chosen by pixel statistics, not by type (panorama, screenshot).
- **Preprocessing is not checked against the app's real tensors** (Pillow here vs the app's Windows decoder). A small difference is likely; its effect on tags is not measured.
- **Out-of-memory behaviour** (error the app can catch, or driver reset) is untested.
- An int8 variant of the new export was not made: fp16 already beats today's int8 file on the card and matches fp32 on accuracy.
- Two experiments that did not help, kept for the record: folding the shape plumbing in the graph (same answers, no speed gain, +0.6 GB memory) and the first export (broken at every batch size
  but 2, fixed by patching upstream's `window_reverse`).
