"""Reference-guided chroma: real colours from a sample photo, DDColor fallback elsewhere."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.spatial import cKDTree
from engines.lab import rgb_to_lab

def _resize(arr, size, resample=Image.BICUBIC):
    return np.asarray(Image.fromarray(np.ascontiguousarray(arr, np.float32), "F").resize(size, resample))

def _feats(L, ab, lam, pos):
    Ln = L / 100.0
    mean = uniform_filter(Ln, 5)
    std = np.sqrt(np.maximum(uniform_filter(Ln * Ln, 5) - mean * mean, 0))
    cols = [Ln, 3.0 * std, lam * ab[0] / 128.0, lam * ab[1] / 128.0]
    if pos:
        h, w = L.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cols += [pos * yy / h, pos * xx / w]
    return np.stack([c.ravel() for c in cols], 1).astype(np.float32)

def ab_correction(L_full, ab_pred_full, ref_rgb01, strength=0.8, m=192, k=7, lam=0.35, aligned=False):
    H, W = L_full.shape
    s = m / max(H, W)
    tw, th = max(8, round(W * s)), max(8, round(H * s))
    tL = _resize(L_full, (tw, th))
    tab = np.stack([_resize(ab_pred_full[i], (tw, th)) for i in range(2)])
    rh, rw = ref_rgb01.shape[:2]
    rs = m / max(rh, rw)
    rsz = (max(8, round(rw * rs)), max(8, round(rh * rs)))
    ref_small = np.asarray(Image.fromarray((ref_rgb01 * 255 + 0.5).astype(np.uint8)).resize(rsz, Image.BICUBIC), np.float32) / 255
    rL, ra, rb = rgb_to_lab(ref_small)
    rab = np.stack([ra, rb])
    pos = 0.6 if aligned else 0.0
    if aligned:
        rL_ = _resize(rL, (tw, th)); rab_ = np.stack([_resize(rab[i], (tw, th)) for i in range(2)])
        ref_f, ref_ab = _feats(rL_, rab_, lam, pos), rab_.reshape(2, -1)
    else:
        ref_f, ref_ab = _feats(rL, rab, lam, 0.0), rab.reshape(2, -1)
    tgt_f = _feats(tL, tab, lam, pos)
    d, idx = cKDTree(ref_f).query(tgt_f, k=k)
    match = np.median(ref_ab[:, idx], axis=2)
    conf = np.exp(-(d[:, 0] / (2.0 * np.median(d[:, 0]) + 1e-6)) ** 2)
    delta_small = (match - tab.reshape(2, -1)) * conf[None] * float(np.clip(strength, 0, 1))
    delta_small = delta_small.reshape(2, th, tw)
    delta_small = np.stack([gaussian_filter(delta_small[i], 1.5) for i in range(2)])
    return np.stack([_resize(delta_small[i], (W, H)) for i in range(2)])
