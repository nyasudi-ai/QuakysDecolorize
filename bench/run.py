"""Benchmark for Exact Restore.  Usage:  python3 bench/run.py [folder_of_colour_photos]
Makes a B&W from each colour photo, degrades a reference copy (rotation, scale, crop, exposure,
white balance, JPEG), restores, and reports dE2000 / SSIM against the true original."""
import io, os, sys, glob
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "worker"))
from engines.exact import exact_restore as _er
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity as ssim

rng = np.random.default_rng(7)

def to_bw(rgb, how):
    if how == "rec709":  g = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    elif how == "mean":  g = rgb.mean(-1)
    else:                g = np.clip((rgb @ np.array([0.3, 0.59, 0.11], np.float32) - .5) * 1.25 + .5, 0, 1)
    return np.repeat(g[..., None], 3, -1)

def degrade(rgb, scenario):
    h, w = rgb.shape[:2]
    if scenario == "identical":     # lossless copy: the engine's accuracy floor
        return png(rgb)
    ang = rng.uniform(-4, 4); zoom = rng.uniform(0.88, 0.98)       # <1: reference shows the whole frame plus margin
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, zoom)
    M[:, 2] += rng.uniform(-0.02, 0.02, 2) * [w, h]
    out = np.clip(cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), 0, 1)
    if scenario == "half_res":
        out = cv2.resize(out, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    if scenario == "exposure":     # same-photo, different exposure (equal on all channels)
        out = np.clip(out ** rng.uniform(0.93, 1.07) * rng.uniform(0.95, 1.05), 0, 1)
    if scenario == "wb_shift":     # white balance changed: NOT recoverable from the B&W, reported for honesty
        out = np.clip(out * rng.uniform(0.92, 1.08, 3), 0, 1)
    if scenario == "geo_png":       # geometry only, lossless
        return png(out)
    buf = io.BytesIO(); Image.fromarray((out * 255 + .5).astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(75, 96)))
    return buf.getvalue()

def png(a):
    b = io.BytesIO(); Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(b, "PNG"); return b.getvalue()

def images(folder):
    if folder:
        for p in sorted(glob.glob(os.path.join(folder, "*.*"))):
            try: yield os.path.basename(p), np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
            except Exception: pass
    else:
        from skimage import data
        for n in ["astronaut", "coffee", "chelsea", "rocket", "retina"]:
            try: yield n, np.asarray(getattr(data, n)(), np.float32)[..., :3] / 255
            except Exception: pass

def exact_restore(bw_png, ref, luma="match"):
    bw = np.asarray(Image.open(io.BytesIO(bw_png)).convert("RGB"), np.float32) / 255
    out, rep = _er(bw, ref, None, luma)
    if out is None: return None, None, rep
    out = np.asarray(out)
    return (out if out.dtype == np.uint8 else (np.clip(out, 0, 1) * 255 + .5).astype(np.uint8)), None, rep

rows = []
SCEN = ["identical", "geo_png", "clean", "half_res", "exposure", "wb_shift"]
LUMA = os.environ.get("LUMA", "match")
folder = sys.argv[1] if len(sys.argv) > 1 else None
for name, rgb in images(folder):
    for how in ["rec709", "mean", "contrast"]:
        for scen in SCEN:
            bw = to_bw(rgb, how); ref = degrade(rgb, scen)
            out, ab, rep = exact_restore(png(bw), ref, LUMA)
            if out is None:
                rows.append((name, how, scen, None, None, None, rep.get("reason"))); continue
            o = out.astype(np.float32) / 255
            de = deltaE_ciede2000(rgb2lab(rgb), rgb2lab(o))
            cov = rep["coverage"]
            s = ssim(rgb, o, channel_axis=-1, data_range=1.0)
            rows.append((name, how, scen, de.mean(), np.percentile(de, 99), s, f"cov={cov} inl={rep['inliers']} mae={rep['photometric_mae_levels']}"))
import collections
by = collections.defaultdict(list); fails = 0
for r in rows:
    if r[3] is None: fails += 1; print("FAILED", r[0], r[1], r[2], r[6]); continue
    by[r[2]].append(r)
print(f"\nluma mode: {LUMA}   runs: {len(rows)}   failures: {fails}")
print(f"{'scenario':10} {'dE mean':>8} {'dE p99':>8} {'SSIM':>7}   (dE2000: below ~1 is invisible to most people)")
for sc in SCEN:
    rs = by.get(sc, [])
    if rs: print(f"{sc:10} {np.mean([r[3] for r in rs]):8.2f} {np.mean([r[4] for r in rs]):8.2f} {np.mean([r[5] for r in rs]):7.3f}")
print("\nnotes: identical = accuracy floor; geo_png = rotated/zoomed lossless reference; clean/half_res/exposure add JPEG,")
print("lower resolution, exposure change; wb_shift changes the colours themselves and cannot be recovered from the B&W.")
worst = sorted([r for r in rows if r[3] is not None and r[2] in ("identical", "geo_png", "clean")], key=lambda r: -r[3])[:5]
print("\nworst 5 (identical/geo_png/clean):")
for r in worst: print(f"  {r[0]:10} {r[1]:9} {r[2]:9} dE {r[3]:.2f} p99 {r[4]:.2f}  {r[6]}")
