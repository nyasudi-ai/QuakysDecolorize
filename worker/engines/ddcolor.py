"""DDColor via ONNX Runtime. Returns a full-size PNG: original lightness + predicted color."""
import io, os, urllib.request
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL_URL = os.getenv("MODEL_URL", "https://huggingface.co/momoapps/optimix-models/resolve/main/ddcolor-paper-tiny-int8.onnx")
MODEL_PATH = os.getenv("MODEL_PATH", "/models/ddcolor.onnx")
MAX_SIDE = int(os.getenv("MAX_SIDE", "4096"))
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

from engines.lab import lab_to_rgb, lum, to_srgb, guided  # noqa: E402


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


def _exact(data, ref, options):
    """Exact Restore at full native resolution. Returns PNG bytes, or None if the reference can't be matched."""
    from engines.exact import exact_restore
    bw = np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"), np.float32) / 255
    luma = options.get("luma", "match")
    out, rep = exact_restore(bw, ref, None, luma)
    print("exact:", rep, flush=True)
    if out is None:
        return None
    if rep["mean_confidence"] < 0.9:  # patchy match: let DDColor fill the low-confidence areas
        H, W = bw.shape[:2]
        fb = Image.open(io.BytesIO(colorize(data, "auto"))).convert("RGB")
        if fb.size != (W, H):
            fb = fb.resize((W, H), Image.BICUBIC)
        out2, rep = exact_restore(bw, ref, np.asarray(fb, np.float32) / 255, luma)
        print("exact+fallback:", rep, flush=True)
        if out2 is not None:
            out = out2
    buf = io.BytesIO()
    Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def colorize(data: bytes, kind: str, ref: bytes | None = None, options: dict | None = None) -> bytes:
    options = options or {}
    if kind == "exact" and ref:
        out = _exact(data, ref, options)
        if out is not None:
            return out
        kind = "auto"  # could not align: fall back to guided colorization with the reference as a hint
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
    ab = np.stack([up(a, (W, H)), up(b, (W, H))])
    if ref:
        from engines.refcolor import ab_correction
        rimg = ImageOps.exif_transpose(Image.open(io.BytesIO(ref))).convert("RGB")
        strength = float(options.get("strength", 80)) / 100.0
        ab = ab + ab_correction(L, ab, np.asarray(rimg, np.float32) / 255, strength, aligned=bool(options.get("aligned")))
    if os.getenv("GUIDE", "1") == "1":
        r = max(4, round(0.004 * max(W, H)))
        ab = np.stack([guided(L / 100.0, ab[i], r) for i in range(2)])
    rgb = lab_to_rgb(L, ab[0], ab[1])
    buf = io.BytesIO()
    Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()
