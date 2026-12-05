"""Face restoration with GFPGAN v1.4 (Apache-2.0). run() returns PNG bytes (JPEG only if the PNG would exceed the result bucket).
Only faces are changed; the rest of the photo stays pixel-identical. Grayscale photos stay grayscale."""
import io, os
import numpy as np
from PIL import Image, ImageOps

MODEL_PATH = os.getenv("GFPGAN_PATH", "/models/GFPGANv1.4.pth")
MAX_SIDE = int(os.getenv("FACE_MAX_SIDE", "6144"))
LIMIT_BYTES = int(os.getenv("RESULT_LIMIT_BYTES", str(46 * 1024 * 1024)))
_g = None


def _load():
    global _g
    if _g is None:
        os.chdir(os.path.dirname(MODEL_PATH))   # facexlib looks for its detector weights in ./gfpgan/weights
        from gfpgan import GFPGANer
        _g = GFPGANer(model_path=MODEL_PATH, upscale=1, arch="clean", channel_multiplier=2, bg_upsampler=None)
    return _g


def run(data: bytes, kind: str, ref=None, mask=None, options=None) -> bytes:
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    W, H = im.size
    if max(W, H) > MAX_SIDE:
        k = MAX_SIDE / max(W, H)
        im = im.resize((max(1, round(W * k)), max(1, round(H * k))), Image.LANCZOS)
    rgb = np.asarray(im)
    gray = float(np.abs(rgb[:, :, 0].astype(np.int16) - rgb[:, :, 1]).mean()) < 2 and \
        float(np.abs(rgb[:, :, 1].astype(np.int16) - rgb[:, :, 2]).mean()) < 2
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    _, faces, out = _load().enhance(bgr, has_aligned=False, only_center_face=False, paste_back=True)
    if not faces or out is None:
        raise ValueError("no face found")
    res = Image.fromarray(np.ascontiguousarray(out[:, :, ::-1]))
    if gray:
        res = res.convert("L").convert("RGB")   # GFPGAN can tint faces; keep a black-and-white photo black and white
    if res.size != (W, H):
        res = res.resize((W, H), Image.LANCZOS)
    buf = io.BytesIO()
    res.save(buf, "PNG")
    if buf.tell() > LIMIT_BYTES:
        for q in (95, 92, 88):
            buf = io.BytesIO()
            res.save(buf, "JPEG", quality=q, subsampling=0)
            if buf.tell() <= LIMIT_BYTES:
                break
    return buf.getvalue()
