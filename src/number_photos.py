"""Rename every image in a directory to 001.jpg, 002.jpg, ... (sorted by current name).

Renames IN PLACE. The old -> new mapping is written to rename_map.csv in the
directory so it can be undone with --undo. Use --dry-run to preview.

Usage:
  .venv-export\\Scripts\\python src/number_photos.py data/photos_q80 --dry-run
  .venv-export\\Scripts\\python src/number_photos.py data/photos_q80
  .venv-export\\Scripts\\python src/number_photos.py data/photos_q80 --undo
"""
import argparse
import csv
import sys
import uuid
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAP = "rename_map.csv"


def two_phase(pairs):
    """Rename via temporary names so new names can't collide with old ones."""
    tmp = []
    for old, new in pairs:
        t = old.with_name(f".tmp_{uuid.uuid4().hex}{old.suffix}")
        old.rename(t)
        tmp.append((t, new))
    for t, new in tmp:
        t.rename(new)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, change nothing")
    ap.add_argument("--undo", action="store_true", help="restore original names from rename_map.csv")
    args = ap.parse_args()

    d = args.dir.resolve()
    if not d.is_dir():
        sys.exit(f"Not a directory: {d}")
    mp = d / MAP

    if args.undo:
        if not mp.exists():
            sys.exit(f"No {MAP} in {d}")
        with open(mp, newline="") as f:
            rows = list(csv.DictReader(f))
        pairs = [(d / r["new"], d / r["old"]) for r in rows]
        missing = [a.name for a, _ in pairs if not a.exists()]
        if missing:
            sys.exit(f"Cannot undo, missing: {missing[:5]}")
        two_phase(pairs)
        mp.unlink()
        print(f"Restored {len(pairs)} names")
        return

    if mp.exists():
        sys.exit(f"{MAP} already exists in {d}: already renamed? (use --undo first)")

    files = sorted((p for p in d.iterdir() if p.is_file() and p.suffix.lower() in EXTS),
                   key=lambda p: p.name.lower())
    if not files:
        sys.exit("No images found")
    width = max(3, len(str(len(files))))
    pairs = [(p, d / f"{i:0{width}d}.jpg") for i, p in enumerate(files, 1)]
    # Extension is forced to .jpg, so refuse if a non-jpg would be mislabelled.
    bad = [p.name for p, _ in pairs if p.suffix.lower() not in (".jpg", ".jpeg")]
    if bad:
        sys.exit(f"{len(bad)} non-JPEG files would get a .jpg name (e.g. {bad[0]}); convert them first")

    for old, new in pairs[:5]:
        print(f"  {old.name} -> {new.name}")
    print(f"  ... {len(pairs)} files")
    if args.dry_run:
        print("Dry run: nothing changed")
        return

    with open(mp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["old", "new"])
        for old, new in pairs:
            w.writerow([old.name, new.name])
    two_phase(pairs)
    print(f"Renamed {len(pairs)} files. Mapping saved to {mp}")


if __name__ == "__main__":
    main()
