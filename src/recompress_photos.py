"""Re-save every photo in a directory as JPEG at a given quality (default 80).

Originals are never touched: output goes to a separate directory.
EXIF (including orientation) is carried over; pixels are not rotated.

Usage:
  .venv-export\\Scripts\\python src/recompress_photos.py data/photos data/photos_q80
  .venv-export\\Scripts\\python src/recompress_photos.py IN OUT --quality 80 --recursive
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="directory of photos")
    ap.add_argument("out", type=Path, help="directory to write JPEGs to (must differ from src)")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality 1-95 (default 80)")
    ap.add_argument("--recursive", action="store_true", help="also walk subdirectories")
    ap.add_argument("--overwrite", action="store_true", help="replace files already in out")
    args = ap.parse_args()

    src, out = args.src.resolve(), args.out.resolve()
    if not src.is_dir():
        sys.exit(f"Not a directory: {src}")
    if src == out:
        sys.exit("out must be a different directory from src (originals are never overwritten)")
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in (src.rglob("*") if args.recursive else src.glob("*"))
                   if p.is_file() and p.suffix.lower() in EXTS and out not in p.parents)

    done = skipped = failed = 0
    in_bytes = out_bytes = 0
    for i, p in enumerate(files, 1):
        dest = out / p.relative_to(src).with_suffix(".jpg")
        if dest.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(p) as im:
                exif = im.info.get("exif")
                icc = im.info.get("icc_profile")
                if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                    rgba = im.convert("RGBA")
                    bg = Image.new("RGB", rgba.size, (255, 255, 255))
                    bg.paste(rgba, mask=rgba.getchannel("A"))
                    im = bg
                else:
                    im = im.convert("RGB")
                kw = {"quality": args.quality, "optimize": True}
                if exif:
                    kw["exif"] = exif
                if icc:
                    kw["icc_profile"] = icc
                im.save(dest, "JPEG", **kw)
            in_bytes += p.stat().st_size
            out_bytes += dest.stat().st_size
            done += 1
        except Exception as e:  # keep going, report at the end
            failed += 1
            print(f"FAILED {p.name}: {type(e).__name__}: {e}", file=sys.stderr)
        if i % 100 == 0:
            print(f"  {i}/{len(files)}")

    print(f"{len(files)} found: {done} written, {skipped} skipped (already exist), {failed} failed")
    if done:
        print(f"size {in_bytes/1e6:.1f} MB -> {out_bytes/1e6:.1f} MB ({out_bytes/in_bytes:.0%})")


if __name__ == "__main__":
    main()
