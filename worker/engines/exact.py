"""Exact Restore: recover the original colours of a photograph from a colour reference of the
SAME photograph.  Not a colorizer -- registration + chroma transfer:
  1. align the reference to the B&W (SIFT+MAGSAC homography, then dense optical-flow refinement)
  2. fit the photometric relationship (channel weights + tone curve) between them
  3. keep the B&W's detail, take the colours from the aligned reference
  4. keep a per-pixel confidence map; blend a fallback (e.g. DDColor) only where confidence is low
exact_restore() returns (rgb01, report) or (None, report) when the two images cannot be matched."""
import io
import numpy as np
import cv2
from PIL import Image, ImageOps

from engines.lab import rgb_to_lab, lum, guided, to_srgb, MI, WHITE

WORK = 2048
MIN_INLIERS = 15


def _decode(data):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return np.asarray(im, np.float32) / 255.0


def _shrink(img, long_side=WORK):
    h, w = img.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)
    return img, s


def _g8(rgb):
    return cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def _coarse(bw_g8, ref_g8):
    clahe = cv2.createCLAHE(2.0, (8, 8))
    a, b = clahe.apply(bw_g8), clahe.apply(ref_g8)
    sift = cv2.SIFT_create(nfeatures=8000)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None, 0, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(good) < MIN_INLIERS:
        return None, len(good), 0
    src = np.float32([kb[g.queryIdx].pt for g in good])
    dst = np.float32([ka[g.trainIdx].pt for g in good])
    H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0)
    if H is None:
        return None, len(good), 0
    return H, len(good), int(mask.sum())


def _photometric(bw01, ref_rgb, valid):
    ys, xs = np.nonzero(valid)
    if len(ys) > 200000:
        sel = np.random.default_rng(0).choice(len(ys), 200000, replace=False)
        ys, xs = ys[sel], xs[sel]
    X = np.c_[ref_rgb[ys, xs], np.ones(len(ys), np.float32)]
    y = bw01[ys, xs]
    keep = np.ones(len(y), bool)
    w = np.array([0.2126, 0.7152, 0.0722, 0.0])
    for _ in range(3):
        w, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        r = np.abs(X @ w - y)
        thr = max(0.02, 2.5 * 1.4826 * np.median(r[keep]))
        keep = r < thr
        if keep.sum() < 500:
            break
    p0 = np.clip(X @ w, 0, 1)
    edges = np.linspace(0, 1, 65)
    ctr, med = [], []
    for i in range(64):
        s = (p0 >= edges[i]) & (p0 <= edges[i + 1]) & keep
        if s.sum() >= 20:
            ctr.append((edges[i] + edges[i + 1]) / 2)
            med.append(np.median(y[s]))
    if len(ctr) >= 4:
        ctr = np.array(ctr); med = np.maximum.accumulate(np.array(med))
        tone = lambda v: np.interp(v, ctr, med)
    else:
        tone = lambda v: v
    f = lambda rgb: np.clip(tone(np.clip(rgb @ w[:3] + w[3], 0, 1)), 0, 1)
    mae = float(np.mean(np.abs(f(ref_rgb[ys, xs]) - y)))
    return f, mae


def _flow(bw8, prox8):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f = dis.calc(bw8, prox8, None)
    b = dis.calc(prox8, bw8, None)
    h, w = bw8.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    b_at = cv2.remap(b, gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err = np.hypot(f[..., 0] + b_at[..., 0], f[..., 1] + b_at[..., 1])
    ok = err < 1.5
    wgt = ok.astype(np.float32)
    num = np.stack([cv2.GaussianBlur(f[..., i] * wgt, (0, 0), 8) for i in range(2)], -1)
    den = cv2.GaussianBlur(wgt, (0, 0), 8)[..., None] + 1e-3
    f = np.where(ok[..., None], f, num / den)
    f = np.stack([cv2.GaussianBlur(f[..., i], (0, 0), 1.0) for i in range(2)], -1)
    lim = 0.05 * max(h, w)
    return np.clip(f, -lim, lim).astype(np.float32), err


def _lab_lin(L, a, b):
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    inv = lambda t: np.where(t ** 3 > 0.008856, t ** 3, (t - 16 / 116) / 7.787)
    return np.stack([inv(fx), inv(fy), inv(fz)], -1).astype(np.float32) * WHITE @ MI.T


def _to_rgb_gamut(L, a, b):
    lin = _lab_lin(L, a, b)
    bad = ((lin < -1e-4) | (lin > 1 + 1e-4)).any(-1)
    if bad.any():
        idx = np.nonzero(bad)
        Lb, ab_, bb = L[idx], a[idx], b[idx]
        lo, hi = np.zeros_like(Lb), np.ones_like(Lb)
        for _ in range(12):
            t = (lo + hi) / 2
            l = _lab_lin(Lb, ab_ * t, bb * t)
            ok = ~((l < -1e-4) | (l > 1 + 1e-4)).any(-1)
            lo, hi = np.where(ok, t, lo), np.where(ok, hi, t)
        a, b = a.copy(), b.copy()
        a[idx], b[idx] = ab_ * lo, bb * lo
        lin = _lab_lin(L, a, b)
    return to_srgb(lin)


def exact_restore(bw_rgb01, ref_bytes, fallback_rgb=None, luma="match"):
    """luma="match": aligned reference colours nudged so their grey equals the B&W.
    luma="bw": L from the B&W, a/b from the reference."""
    rep = {"ok": False}
    H, W = bw_rgb01.shape[:2]
    ref = _decode(ref_bytes)
    bw_w, sb = _shrink(bw_rgb01)
    ref_w, sr = _shrink(ref)
    hw, ww = bw_w.shape[:2]

    Hc, nm, ni = _coarse(_g8(bw_w), _g8(ref_w))
    rep.update(matches=nm, inliers=ni)
    if Hc is None or ni < MIN_INLIERS:
        rep["reason"] = "could not align"
        return None, rep

    ref_wp = cv2.warpPerspective(ref_w, Hc, (ww, hw), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ones = cv2.warpPerspective(np.ones(ref_w.shape[:2], np.float32), Hc, (ww, hw), flags=cv2.INTER_LINEAR)
    valid = ones > 0.99
    cov = float(valid.mean())
    rep["coverage"] = round(cov, 4)
    if cov < 0.15:
        rep["reason"] = "reference covers too little of the photo"
        return None, rep

    bw01 = bw_w.mean(-1).astype(np.float32)
    tone, mae = _photometric(bw01, ref_wp, valid)
    rep["photometric_mae_levels"] = round(mae * 255, 2)
    prox = tone(ref_wp)
    flow, ferr = _flow((bw01 * 255 + 0.5).astype(np.uint8), (prox * 255 + 0.5).astype(np.uint8))

    res = cv2.GaussianBlur(np.abs(prox - bw01), (0, 0), 3)
    conf_w = valid.astype(np.float32) * np.exp(-(ferr / 2.5) ** 2) * np.exp(-(res / 0.15) ** 2)
    conf_w = cv2.GaussianBlur(conf_w, (0, 0), 2)
    rep["mean_confidence"] = round(float(conf_w[valid].mean()) if valid.any() else 0.0, 4)

    Hf = np.diag([1 / sb, 1 / sb, 1.0]) @ Hc @ np.diag([sr, sr, 1.0])
    ref_full = np.clip(cv2.warpPerspective(ref, Hf, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), 0, 1).astype(np.float32)
    sc = float(np.sqrt(abs(np.linalg.det(Hf[:2, :2]))))
    rep["bw_px_per_ref_px"] = round(sc, 3)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    fl = cv2.resize(flow, (W, H), interpolation=cv2.INTER_LINEAR) * (W / ww)
    ref_al = np.clip(cv2.remap(ref_full, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), 0, 1)
    conf = np.clip(cv2.resize(conf_w, (W, H), interpolation=cv2.INTER_LINEAR), 0, 1)

    bw_g = bw_rgb01.mean(-1).astype(np.float32)
    if luma == "match":
        delta = bw_g - tone(ref_al)
        rgb = np.clip(ref_al + delta[..., None], 0, 1)
        L, a, b = rgb_to_lab(rgb)
    else:
        L, _ = lum(bw_rgb01)
        _, a, b = rgb_to_lab(ref_al)
    if sc > 1.1:
        r = max(2, round(0.002 * max(H, W)))
        Lg = lum(bw_rgb01)[0] / 100.0
        a = guided(Lg, a, r, 2e-4); b = guided(Lg, b, r, 2e-4)
    out = _to_rgb_gamut(L.astype(np.float32), a.astype(np.float32), b.astype(np.float32))
    if fallback_rgb is not None:
        out = conf[..., None] * out + (1 - conf[..., None]) * fallback_rgb
    rep["ok"] = True
    return np.clip(out, 0, 1).astype(np.float32), rep
