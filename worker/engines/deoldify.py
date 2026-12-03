"""DeOldify (artistic) engine. EXPERIMENTAL: needs the DeOldify repo + weights, see Dockerfile.deoldify."""
import io, os, tempfile
from pathlib import Path
from PIL import Image, ImageOps
from deoldify import device
from deoldify.device_id import DeviceId

device.set(device=DeviceId.GPU0 if os.getenv("USE_GPU") == "1" else DeviceId.CPU)
from deoldify.visualize import get_image_colorizer  # noqa: E402

_c = get_image_colorizer(artistic=True)
RF = int(os.getenv("RENDER_FACTOR", "35"))
print("deoldify ready, render_factor", RF, flush=True)


def colorize(data: bytes, kind: str) -> bytes:
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "in.png"
        im.save(p)
        out = _c.get_transformed_image(p, render_factor=RF, watermarked=False, post_process=True)
    if out.size != im.size:
        out = out.resize(im.size, Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return buf.getvalue()
