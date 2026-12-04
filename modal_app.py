"""Serverless worker on Modal. A job upload pings `kick`; `sweep` is the 1-minute safety net.
Deploy: modal deploy modal_app.py   (done by .github/workflows/modal.yml)"""
import modal

MODEL_URL = "https://huggingface.co/momoapps/optimix-models/resolve/main/ddcolor-paper-tiny-int8.onnx"

app = modal.App("quakys-colorize")
sb = modal.Secret.from_name("supabase")  # SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY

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


@app.function(image=heavy, secrets=[sb], cpu=4, memory=8192, timeout=900,
              max_containers=3, scaledown_window=60)
def drain():
    import sys
    sys.path.insert(0, "/root/worker")
    from worker_core import run
    run(["ddcolor"], idle_exit=20)


@app.function(image=light, secrets=[sb])
@modal.fastapi_endpoint(method="POST")
def kick():
    import sys
    sys.path.insert(0, "/root/worker")
    from worker_core import pending
    n = pending()
    if n:
        drain.spawn()
    return {"pending": n}


@app.function(image=light, secrets=[sb], schedule=modal.Period(minutes=1))
def sweep():
    import datetime, sys
    sys.path.insert(0, "/root/worker")
    from worker_core import pending, janitor
    if pending():
        drain.spawn()
    if datetime.datetime.utcnow().minute % 30 == 0:
        janitor()
