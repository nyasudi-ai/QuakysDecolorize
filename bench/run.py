import io, sys, time, numpy as np, cv2
from PIL import Image
sys.path.insert(0, "/data/data/com.termux/files/home/QuakysDecolorize/worker")
from engines.exact import exact_restore
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage import data
rng = np.random.default_rng(7)
def degrade(rgb, scen):
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), rng.uniform(-4, 4), rng.uniform(0.88, 0.98))
    M[:, 2] += rng.uniform(-0.02, 0.02, 2) * [w, h]
    out = np.clip(cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), 0, 1)
    if scen == "half_res": out = cv2.resize(out, (w//2, h//2), interpolation=cv2.INTER_AREA)
    if scen == "exposure": out = np.clip(out ** rng.uniform(0.93, 1.07) * rng.uniform(0.95, 1.05), 0, 1)
    if scen == "wb_shift": out = np.clip(out * rng.uniform(0.92, 1.08, 3), 0, 1)
    b = io.BytesIO(); Image.fromarray((out*255+.5).astype(np.uint8)).save(b, "JPEG", quality=int(rng.integers(75, 96))); return b.getvalue()
res = {}
for n in ["astronaut", "coffee", "chelsea", "rocket"]:
    rgb = np.asarray(getattr(data, n)(), np.float32)[..., :3] / 255
    bw = np.repeat((rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None], 3, -1)
    for scen in ["clean", "half_res", "exposure", "wb_shift"]:
        t = time.time(); out, rep = exact_restore(bw, degrade(rgb, scen)); dt = time.time() - t
        if out is None: print(f"{n:10} {scen:9} FAILED {rep}"); res.setdefault(scen, []).append(None); continue
        de = deltaE_ciede2000(rgb2lab(rgb), rgb2lab(out))
        res.setdefault(scen, []).append(de.mean())
        print(f"{n:10} {scen:9} dE mean {de.mean():5.2f}  p99 {np.percentile(de, 99):5.2f}  conf {rep['mean_confidence']:.2f} inl {rep['inliers']} {dt:.1f}s")
print()
for k, v in res.items():
    ok = [x for x in v if x is not None]
    print(f"{k:9} mean dE {np.mean(ok) if ok else float('nan'):.2f}  failures {len(v)-len(ok)}/{len(v)}")
