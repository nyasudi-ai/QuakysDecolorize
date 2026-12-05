"""Real-ESRGAN x4plus via spandrel. run() returns PNG bytes."""
import io, os
import numpy as np
import torch
from PIL import Image, ImageOps

MODEL_PATH = os.getenv("REALESRGAN_PATH", "/models/RealESRGAN_x4plus.pth")
MAX_OUT = int(os.getenv("MAX_OUT_SIDE", "6144"))
TILE = int(os.getenv("TILE", "384"))
PAD = 24
LIMIT_BYTES = int(os.getenv("RESULT_LIMIT_BYTES", str(46 * 1024 * 1024)))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = None


def _load():
    global _model
    if _model is None:
        from spandrel import ModelLoader
        _model = ModelLoader().load_from_file(MODEL_PATH).to(DEV).eval()
    return _model


def _tiled(model, x, scale):
    _, _, H, W = x.shape
    out = torch.zeros(1, 3, H * scale, W * scale)
    for y in range(0, H, TILE):
        for xx in range(0, W, TILE):
            y0, x0 = max(y - PAD, 0), max(xx - PAD, 0)
            y1, x1 = min(y + TILE + PAD, H), min(xx + TILE + PAD, W)
            with torch.no_grad():
                o = model(x[:, :, y0:y1, x0:x1].to(DEV)).cpu()
            th, tw = min(TILE, H - y), min(TILE, W - xx)
            oy, ox = (y - y0) * scale, (xx - x0) * scale
            out[:, :, y * scale:(y + th) * scale, xx * scale:(xx + tw) * scale] = \
                o[:, :, oy:oy + th * scale, ox:ox + tw * scale]
    return out


def run(data: bytes, kind: str, ref=None, mask=None, options=None) -> bytes:
    options = options or {}
    s = 2 if int(options.get("scale", 4)) == 2 else 4
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    W, H = im.size
    tw, th = W * s, H * s
    if max(tw, th) > MAX_OUT:
        k = MAX_OUT / max(tw, th)
        tw, th = max(1, round(tw * k)), max(1, round(th * k))
    model = _load()
    ms = int(model.scale)
    if max(W, H) * ms > MAX_OUT * 3 // 2:      # up to 1.5x oversampling is fine: it is resampled down at the end
        k = MAX_OUT * 1.5 / (max(W, H) * ms)
        im = im.resize((max(1, round(W * k)), max(1, round(H * k))), Image.LANCZOS)
    x = torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1).unsqueeze(0)
    y = _tiled(model, x, ms)
    arr = y.squeeze(0).permute(1, 2, 0).clamp_(0, 1).mul_(255).add_(0.5).to(torch.uint8).numpy()   # in place: big images
    out = Image.fromarray(arr)
    if out.size != (tw, th):
        out = out.resize((tw, th), Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    if buf.tell() > LIMIT_BYTES:               # Supabase result bucket limit is 50 MB
        for q in (95, 92, 88):
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=q, subsampling=0)
            if buf.tell() <= LIMIT_BYTES:
                break
    return buf.getvalue()
