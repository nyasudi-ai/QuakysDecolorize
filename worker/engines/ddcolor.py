"""DDColor via ONNX Runtime. Returns a full-size PNG: original lightness + predicted color."""
import io, os, urllib.request
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL_URL = os.getenv("MODEL_URL", "https://huggingface.co/momoapps/optimix-models/resolve/main/ddcolor-paper-tiny-int8.onnx")
MODEL_PATH = os.getenv("MODEL_PATH", "/models/ddcolor.onnx")
MAX_SIDE = int(os.getenv("MAX_SIDE", "3072"))
TTA = os.getenv("TTA", "1") == "1"

if not os.path.exists(MODEL_PATH):
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    print("downloading model...", flush=True)
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "qualys-colorize-worker"})
    with urllib.request.urlopen(req) as r, open(MODEL_PATH + ".part", "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.rename(MODEL_PATH + ".part", MODEL_PATH)

so = ort.SessionOptions()
so.intra_op_num_threads = int(os.getenv("THREADS", os.cpu_count() or 2))
providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
sess = ort.InferenceSession(MODEL_PATH, so, providers=providers)
inp = sess.get_inputs()[0]
CH = inp.shape[1] if isinstance(inp.shape[1], int) else 3
N = inp.shape[2] if isinstance(inp.shape[2], int) else (256 if CH == 1 else 512)
print(f"ddcolor ready: {providers[0]} input={inp.shape} n={N} tta={TTA}", flush=True)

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


def lum(rgb):
    y = to_lin(rgb) @ M[1]
    f = np.where(y > 0.008856, np.cbrt(y), 7.787 * y + 16 / 116)
    return 116 * f - 16, y


def lab_to_rgb(L, a, b):
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    inv = lambda t: np.where(t ** 3 > 0.008856, t ** 3, (t - 16 / 116) / 7.787)
    xyz = np.stack([inv(fx), inv(fy), inv(fz)], -1) * WHITE
    return to_srgb(xyz @ MI.T)


def stretch(g):
    lo, hi = np.percentile(g, [0.4, 99.6])
    if hi - lo < 30 / 255:
        return g
    return np.clip((g - lo) / (hi - lo), 0, 1)


def infer(small, flip, faded):
    img = small[:, ::-1] if flip else small
    L, y = lum(img)
    if CH == 1:
        x = ((L - 50) / 100)[None, None].astype(np.float32)
    else:
        g = to_srgb(y).astype(np.float32)
        if faded:
            g = stretch(g)
        x = np.stack([g, g, g])[None]
    out = sess.run(None, {inp.name: np.ascontiguousarray(x)})[0][0]
    a, b = out[0].copy(), out[1].copy()
    if max(np.abs(a).max(), np.abs(b).max()) <= 2:
        a, b = a * 110, b * 110
    if flip:
        a, b = a[:, ::-1], b[:, ::-1]
    return a, b


def up(ch, size):
    return np.asarray(Image.fromarray(np.ascontiguousarray(ch, np.float32), "F").resize(size, Image.BICUBIC))


def colorize(data: bytes, kind: str) -> bytes:
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    W, H = im.size
    small = np.asarray(im.resize((N, N), Image.BICUBIC), np.float32) / 255
    faded = kind == "old"
    res = [infer(small, False, faded)] + ([infer(small, True, faded)] if TTA else [])
    a = sum(r[0] for r in res) / len(res)
    b = sum(r[1] for r in res) / len(res)
    L, _ = lum(np.asarray(im, np.float32) / 255)
    rgb = lab_to_rgb(L, up(a, (W, H)), up(b, (W, H)))
    buf = io.BytesIO()
    Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()
