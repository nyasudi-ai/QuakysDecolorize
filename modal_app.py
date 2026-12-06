"""Serverless workers on Modal. A job upload pings `kick`; `sweep` is the 1-minute safety net.
Deploy: modal deploy modal_app.py   (done by .github/workflows/modal.yml)"""
import modal

MODEL_URL = "https://huggingface.co/momoapps/optimix-models/resolve/main/ddcolor-paper-tiny-int8.onnx"
ESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
GFPGAN_URL = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

app = modal.App("quakys-colorize")
sb = modal.Secret.from_name("supabase")  # SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY
diffbir_cache = modal.Volume.from_name("diffbir-cache", create_if_missing=True)

light = modal.Image.debian_slim(python_version="3.11").pip_install("httpx", "fastapi[standard]").add_local_dir(
    "worker", "/root/worker", ignore=["engines", "Dockerfile*", "__pycache__"])

heavy = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("onnxruntime", "numpy", "pillow", "httpx", "scipy", "opencv-contrib-python-headless", "scikit-image")
    .run_commands(
        "mkdir -p /models",
        f"python -c \"import urllib.request; urllib.request.urlretrieve('{MODEL_URL}', '/models/ddcolor.onnx')\"",
    )
    .env({"MODEL_PATH": "/models/ddcolor.onnx", "THREADS": "4", "TTA": "1"})
    .add_local_dir("worker", "/root/worker", ignore=["Dockerfile*", "__pycache__"])
)

gpu_esrgan = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "spandrel", "numpy", "pillow", "httpx")
    .run_commands(
        "mkdir -p /models",
        f"python -c \"import urllib.request; urllib.request.urlretrieve('{ESRGAN_URL}', '/models/RealESRGAN_x4plus.pth')\"",
    )
    .env({"REALESRGAN_PATH": "/models/RealESRGAN_x4plus.pth"})
    .add_local_dir("worker", "/root/worker", ignore=["Dockerfile*", "__pycache__"])
)

gpu_lama = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0").pip_install("torch", "torchvision", "simple-lama-inpainting", "httpx")
    .run_commands("python -c \"from simple_lama_inpainting import SimpleLama; SimpleLama()\"")
    .add_local_dir("worker", "/root/worker", ignore=["Dockerfile*", "__pycache__"])
)

gpu_diffbir = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .run_commands(
        "git clone --depth 1 https://github.com/XPixelGroup/DiffBIR /root/DiffBIR",
        "pip install -r /root/DiffBIR/requirements.txt",
    )
    .pip_install("httpx", "pillow")
    .env({"DIFFBIR_DIR": "/root/DiffBIR", "DIFFBIR_CACHE": "/cache",
          "HF_HOME": "/cache/hf", "TORCH_HOME": "/cache/torch"})
    .add_local_dir("worker", "/root/worker", ignore=["Dockerfile*", "__pycache__"])
)


analyzer_img = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("opencv-contrib-python-headless", "numpy", "pillow", "httpx")
    .run_commands(
        "mkdir -p /models",
        f"python -c \"import urllib.request; urllib.request.urlretrieve('{YUNET_URL}', '/models/yunet.onnx')\" || true",
    )
    .env({"YUNET_PATH": "/models/yunet.onnx"})
    .add_local_dir("worker", "/root/worker", ignore=["Dockerfile*", "__pycache__"])
)


gpu_gfpgan = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("numpy<2", "torch==2.1.2", "torchvision==0.16.2", "opencv-python-headless", "gfpgan", "pillow", "httpx")
    .run_commands(
        "sed -i 's/from torchvision.transforms.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/' "
        "$(python -c \"import sysconfig;print(sysconfig.get_paths()['purelib'])\")/basicsr/data/degradations.py || true",
        "mkdir -p /models",
        f"python -c \"import urllib.request; urllib.request.urlretrieve('{GFPGAN_URL}', '/models/GFPGANv1.4.pth')\"",
        "cd /models && python -c \"from gfpgan import GFPGANer; GFPGANer(model_path='/models/GFPGANv1.4.pth', upscale=1, arch='clean', channel_multiplier=2, bg_upsampler=None)\"",
    )
    .env({"GFPGAN_PATH": "/models/GFPGANv1.4.pth"})
    .add_local_dir("worker", "/root/worker", ignore=["Dockerfile*", "__pycache__"])
)


@app.function(image=heavy, secrets=[sb], cpu=4, memory=16384, timeout=1800,
              max_containers=3, scaledown_window=60)
def drain():
    import sys
    sys.path.insert(0, "/root/worker")
    from worker_core import run
    run(["ddcolor"], idle_exit=20)


@app.function(image=gpu_esrgan, secrets=[sb], gpu="T4", memory=8192, timeout=900,
              max_containers=2, scaledown_window=60)
def drain_realesrgan():
    import sys
    sys.path.insert(0, "/root/worker")
    from worker_core import run
    run(["realesrgan"], idle_exit=20)


@app.function(image=gpu_lama, secrets=[sb], gpu="T4", memory=8192, timeout=900,
              max_containers=2, scaledown_window=60)
def drain_lama():
    import sys
    sys.path.insert(0, "/root/worker")
    from worker_core import run
    run(["lama"], idle_exit=20)


@app.function(image=gpu_diffbir, secrets=[sb], gpu="A10G", memory=16384, timeout=1800,
              max_containers=1, scaledown_window=120, volumes={"/cache": diffbir_cache})
def drain_diffbir():
    import sys
    sys.path.insert(0, "/root/worker")
    from worker_core import run
    try:
        run(["diffbir"], idle_exit=30)
    finally:
        diffbir_cache.commit()


@app.function(image=gpu_gfpgan, secrets=[sb], gpu="T4", memory=8192, timeout=900,
              max_containers=2, scaledown_window=60)
def drain_gfpgan():
    import sys
    sys.path.insert(0, "/root/worker")
    from worker_core import run
    run(["gfpgan"], idle_exit=20)


@app.function(image=analyzer_img, secrets=[sb], cpu=2, memory=4096, timeout=300,
              max_containers=3, scaledown_window=60)
def drain_analyzer():
    import sys
    sys.path.insert(0, "/root/worker")
    from worker_core import run
    run(["analyzer"], idle_exit=20)


DRAINS = (("ddcolor", drain), ("realesrgan", drain_realesrgan),
          ("lama", drain_lama), ("diffbir", drain_diffbir), ("gfpgan", drain_gfpgan), ("analyzer", drain_analyzer))


def _spawn_pending():
    from worker_core import pending
    started = {}
    for eng, fn in DRAINS:
        n = pending([eng])
        if n:
            fn.spawn()
        started[eng] = bool(n)
    return started


@app.function(image=light, secrets=[sb])
@modal.fastapi_endpoint(method="POST")
def kick():
    import sys
    sys.path.insert(0, "/root/worker")
    return {"pending": _spawn_pending()}


@app.function(image=light, secrets=[sb], schedule=modal.Period(minutes=1))
def sweep():
    import datetime, sys
    sys.path.insert(0, "/root/worker")
    from worker_core import janitor
    _spawn_pending()
    if datetime.datetime.utcnow().minute % 30 == 0:
        janitor()
