"""The PiroVai app's RAM++ preprocessing, reproduced exactly (RamEngine.Analyze + RgbImage.Sample).

1. Decode upright (EXIF orientation applied), RGB, scaled down so the longest edge is at most 1600 px
   (FaceEngine.DecodeMaxEdge). The app uses the Windows decoder for this; Pillow's reduce is the stand-in,
   so the last digits can differ.
2. Squash to 384 x 384 by bilinear sampling at pixel centres, (x + 0.5) * scale - 0.5, with NO antialiasing
   and NO edge clamping: a sample outside [0, W-1] x [0, H-1] is 0 (as in RgbImage.Sample).
3. (pixel / 255 - mean) / std, ImageNet mean/std, NCHW, RGB, float32.

Do not "improve" this.
"""
import numpy as np
from PIL import Image, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.heic'}

SIZE = 384
DECODE_MAX_EDGE = 1600
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode(path, max_edge=DECODE_MAX_EDGE):
    """Upright RGB uint8 array [H, W, 3], longest edge <= max_edge."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if max(w, h) > max_edge:
            s = max_edge / max(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        return np.asarray(im)


def squash_sample(img, size=SIZE):
    """Port of RamEngine.Analyze's loop: float32 [size, size, 3], values 0..255."""
    h, w, _ = img.shape
    xs = (np.arange(size, dtype=np.float32) + 0.5) * np.float32(w / size) - np.float32(0.5)
    ys = (np.arange(size, dtype=np.float32) + 0.5) * np.float32(h / size) - np.float32(0.5)
    x0 = xs.astype(np.int32)  # (int) truncation; only non-negative values survive the bounds mask
    y0 = ys.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xs - x0)[None, :, None]
    fy = (ys - y0)[:, None, None]
    inside = ((xs >= 0) & (xs <= w - 1))[None, :, None] & ((ys >= 0) & (ys <= h - 1))[:, None, None]
    x0c, x1c = np.clip(x0, 0, w - 1), np.clip(x1, 0, w - 1)
    y0c, y1c = np.clip(y0, 0, h - 1), np.clip(y1, 0, h - 1)
    f = img.astype(np.float32)
    p00 = f[y0c][:, x0c]
    p10 = f[y0c][:, x1c]
    p01 = f[y1c][:, x0c]
    p11 = f[y1c][:, x1c]
    top = p00 + (p10 - p00) * fx
    bottom = p01 + (p11 - p01) * fx
    out = top + (bottom - top) * fy
    return np.where(inside, out, np.float32(0)).astype(np.float32)


def preprocess(path):
    """Photo path -> float32 [1, 3, 384, 384], ready for the model's `input`."""
    s = squash_sample(decode(path))
    x = (s / np.float32(255) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None]).astype(np.float32)


def load_tags(data_dir="data"):
    names = [l.rstrip("\r\n") for l in open(f"{data_dir}/ram_tag_list.txt", encoding="utf-8")]
    thr = np.array([float(l) for l in open(f"{data_dir}/ram_tag_list_threshold.txt")], dtype=np.float32)
    assert len(names) == 4585 and len(thr) == 4585, (len(names), len(thr))
    return names, thr


def pick(logits, names, thr, top=40):
    """RamEngine.Pick: sigmoid, keep p > threshold (threshold >= 1 is off), surest 40, score = p."""
    p = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    keep = np.where((thr < 1) & (p > thr))[0]
    keep = keep[np.argsort(-p[keep])][:top]
    return [(names[i], float(p[i])) for i in keep]
