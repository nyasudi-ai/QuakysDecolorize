"""Shared sRGB <-> Lab helpers (D65) plus edge-aware guided filter."""
import numpy as np
from scipy.ndimage import uniform_filter

M = np.array([[0.4124564, 0.3575761, 0.1804375],
              [0.2126729, 0.7151522, 0.0721750],
              [0.0193339, 0.1191920, 0.9503041]], np.float32)
MI = np.linalg.inv(M).astype(np.float32)
WHITE = np.array([0.95047, 1.0, 1.08883], np.float32)

def to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)

def _f(t):
    return np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16 / 116)

def lum(rgb):
    y = to_lin(rgb) @ M[1]
    return 116 * _f(y) - 16, y

def rgb_to_lab(rgb):
    xyz = (to_lin(rgb) @ M.T) / WHITE
    f = _f(xyz)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])

def lab_to_rgb(L, a, b):
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    inv = lambda t: np.where(t ** 3 > 0.008856, t ** 3, (t - 16 / 116) / 7.787)
    xyz = np.stack([inv(fx), inv(fy), inv(fz)], -1) * WHITE
    return to_srgb(xyz @ MI.T)

def guided(guide, p, r, eps=1e-3):
    size = 2 * r + 1
    box = lambda x: uniform_filter(x, size=size, mode="reflect")
    g = guide.astype(np.float32); p = p.astype(np.float32)
    mg, mp = box(g), box(p)
    var = box(g * g) - mg * mg
    cov = box(g * p) - mg * mp
    a = cov / (var + eps)
    b = mp - a * mg
    return box(a) * g + box(b)
