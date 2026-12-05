"""LaMa inpainting via simple-lama-inpainting. run() returns PNG bytes."""
import io, os
from PIL import Image, ImageFilter, ImageOps

MAX_SIDE = int(os.getenv("LAMA_MAX_SIDE", "2048"))
_model = None


def _load():
    global _model
    if _model is None:
        from simple_lama_inpainting import SimpleLama
        _model = SimpleLama()
    return _model


def run(data: bytes, kind: str, ref=None, mask=None, options=None) -> bytes:
    if not mask:
        raise ValueError("inpaint needs a mask")
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    W, H = im.size
    m = Image.open(io.BytesIO(mask)).convert("L").resize((W, H), Image.NEAREST)
    m = m.point(lambda v: 255 if v > 127 else 0)
    if m.getbbox() is None:
        raise ValueError("mask is empty")
    k = max(5, int(0.004 * max(W, H)) | 1)
    m = m.filter(ImageFilter.MaxFilter(k))
    wi, mi = im, m
    s = MAX_SIDE / max(W, H)
    if s < 1:
        size = (max(8, round(W * s)), max(8, round(H * s)))
        wi, mi = im.resize(size, Image.LANCZOS), m.resize(size, Image.NEAREST)
    res = _load()(wi, mi).convert("RGB")
    if res.size != wi.size:
        res = res.crop((0, 0, wi.size[0], wi.size[1]))
    if s < 1:
        res = res.resize((W, H), Image.LANCZOS)
    out = Image.composite(res, im, m.filter(ImageFilter.GaussianBlur(2)))
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()
