"""DiffBIR v2.1 blind restoration via the repo's inference.py. run() returns PNG bytes."""
import glob, io, os, shutil, subprocess, sys, tempfile
from PIL import Image, ImageOps

REPO = os.getenv("DIFFBIR_DIR", "/root/DiffBIR")
CACHE = os.getenv("DIFFBIR_CACHE", "")
MAX_SIDE = int(os.getenv("DIFFBIR_MAX_SIDE", "1024"))


def _link_weights():
    if not CACHE:
        return
    os.makedirs(f"{CACHE}/weights", exist_ok=True)
    link = f"{REPO}/weights"
    if not os.path.islink(link):
        shutil.rmtree(link, ignore_errors=True)
        os.symlink(f"{CACHE}/weights", link)


def run(data: bytes, kind: str, ref=None, mask=None, options=None) -> bytes:
    _link_weights()
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    W, H = im.size
    s = MAX_SIDE / max(W, H)
    work = im.resize((max(8, round(W * s)), max(8, round(H * s))), Image.LANCZOS) if s < 1 else im
    with tempfile.TemporaryDirectory() as d:
        inp, out = os.path.join(d, "in"), os.path.join(d, "out")
        os.makedirs(inp)
        work.save(os.path.join(inp, "photo.png"))
        cmd = [sys.executable, "-u", "inference.py", "--task", "sr", "--upscale", "1",
               "--version", "v2.1", "--captioner", "none", "--cfg_scale", "8",
               "--noise_aug", "0", "--input", inp, "--output", out, "--device", "cuda"]
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError("diffbir: " + (p.stderr or p.stdout).strip()[-170:])
        files = sorted(glob.glob(os.path.join(out, "**", "*.png"), recursive=True))
        if not files:
            raise RuntimeError("diffbir produced no output")
        res = Image.open(files[0]).convert("RGB")
    if res.size != (W, H):
        res = res.resize((W, H), Image.LANCZOS)
    buf = io.BytesIO()
    res.save(buf, "PNG")
    return buf.getvalue()
