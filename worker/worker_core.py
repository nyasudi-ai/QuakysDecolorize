import datetime, importlib, os, sys, time, traceback, uuid
import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
WORKER = os.getenv("WORKER_ID", uuid.uuid4().hex[:8])
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "7"))
_h = {"apikey": KEY}
if KEY.startswith("eyJ"):  # legacy JWT service_role key; new sb_secret_ keys go in apikey only
    _h["Authorization"] = f"Bearer {KEY}"
http = httpx.Client(timeout=180, headers=_h)


def rpc(name, **kw):
    r = http.post(f"{URL}/rest/v1/rpc/{name}", json=kw)
    r.raise_for_status()
    return r.json() if r.content else None


def pending(engines=None) -> bool:
    cutoff = (datetime.datetime.utcnow() - datetime.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S")
    params = {"select": "id", "limit": "1",
              "or": f"(status.eq.queued,and(status.eq.processing,started_at.lt.{cutoff}))"}
    if engines:
        params["engine"] = f"in.({','.join(engines)})"
    r = http.get(f"{URL}/rest/v1/jobs", params=params)
    return r.status_code == 200 and len(r.json()) > 0


def janitor():
    cutoff = (datetime.datetime.utcnow() - datetime.timedelta(days=RETENTION_DAYS)).isoformat()
    r = http.get(f"{URL}/rest/v1/jobs", params={
        "select": "id,result_path", "status": "eq.done", "purged": "eq.false",
        "created_at": f"lt.{cutoff}", "limit": "100"})
    rows = r.json() if r.status_code == 200 else []
    paths = [x["result_path"] for x in rows if x.get("result_path")]
    if paths:
        http.request("DELETE", f"{URL}/storage/v1/object/results", json={"prefixes": paths})
    for x in rows:
        http.patch(f"{URL}/rest/v1/jobs", params={"id": f"eq.{x['id']}"}, json={"purged": True})


def janitor_analyses():
    """Analyses nobody used within 2 hours: delete their uploaded photo and reference."""
    cutoff = (datetime.datetime.utcnow() - datetime.timedelta(hours=2)).isoformat()
    r = http.get(f"{URL}/rest/v1/jobs", params={
        "select": "id,input_path,ref_path", "kind": "eq.analyze", "status": "eq.done", "purged": "eq.false",
        "created_at": f"lt.{cutoff}", "limit": "100"})
    rows = r.json() if r.status_code == 200 else []
    paths = [p for x in rows for p in (x.get("input_path"), x.get("ref_path")) if p]
    if paths:
        http.request("DELETE", f"{URL}/storage/v1/object/uploads", json={"prefixes": paths})
    for x in rows:
        http.patch(f"{URL}/rest/v1/jobs", params={"id": f"eq.{x['id']}"}, json={"purged": True})


_FN = {"ddcolor": "drain", "realesrgan": "drain_realesrgan", "lama": "drain_lama",
       "diffbir": "drain_diffbir", "gfpgan": "drain_gfpgan"}


def _spawn_next(engine):
    """Start the next step's worker right away. If this fails, the 1-minute sweep starts it."""
    try:
        import modal
        modal.Function.from_name("quakys-colorize", _FN[engine]).spawn()
    except Exception:
        traceback.print_exc()


def process(job, engine):
    t0 = time.time()
    r = http.get(f"{URL}/storage/v1/object/uploads/{job['input_path']}")
    r.raise_for_status()
    ref = None
    if job.get("ref_path"):
        ref = http.request("GET", f"{URL}/storage/v1/object/uploads/{job['ref_path']}").content
    mask = None
    if job.get("mask_path"):
        mask = http.request("GET", f"{URL}/storage/v1/object/uploads/{job['mask_path']}").content
    opts = job.get("options") or {}
    if job["kind"] == "analyze":                   # measure only: keep the uploads for the real run
        rep = engine.analyze(r.content, ref)
        rpc("complete_report", p_id=job["id"], p_report=rep)
        print(f"job {job['id']} analysed in {time.time()-t0:.1f}s", flush=True)
        return
    fn = getattr(engine, "run", None)
    png = fn(r.content, job["kind"], ref, mask, opts) if fn else engine.colorize(r.content, job["kind"], ref, opts)
    jpeg = png[:3] == b"\xff\xd8\xff"          # an engine may return JPEG when the PNG would be too big
    steps = job.get("steps") or []
    step = job.get("step") or 0
    if step + 1 < len(steps):                      # more steps to go: hand the intermediate to the next engine
        if not jpeg and len(png) > 45 * 1024 * 1024:   # intermediates must fit the 50 MB bucket limit
            import io
            from PIL import Image
            b = io.BytesIO()
            Image.open(io.BytesIO(png)).convert("RGB").save(b, "JPEG", quality=95, subsampling=0)
            png, jpeg = b.getvalue(), True
        mid = f"{job['user_id']}/{job['id']}.s{step + 1}.{'jpg' if jpeg else 'png'}"
        r = http.post(f"{URL}/storage/v1/object/uploads/{mid}", content=png,
                      headers={"Content-Type": "image/jpeg" if jpeg else "image/png", "x-upsert": "true"})
        r.raise_for_status()
        rpc("advance_job", p_id=job["id"], p_input=mid)
        try:   # the job is already safely queued for its next step; nothing below may fail it
            drop = [job["input_path"]] + ([job["mask_path"]] if job.get("mask_path") and job["kind"] == "inpaint" else [])
            http.request("DELETE", f"{URL}/storage/v1/object/uploads", json={"prefixes": drop})
        except Exception:
            traceback.print_exc()
        _spawn_next(steps[step + 1]["engine"])
        print(f"job {job['id']} step {step + 1}/{len(steps)} ({job['kind']}) done in {time.time()-t0:.1f}s", flush=True)
        return
    out = f"{job['user_id']}/{job['id']}.{'jpg' if jpeg else 'png'}"
    r = http.post(f"{URL}/storage/v1/object/results/{out}", content=png,
                  headers={"Content-Type": "image/jpeg" if jpeg else "image/png", "x-upsert": "true"})
    r.raise_for_status()
    rpc("complete_job", p_id=job["id"], p_path=out)
    http.request("DELETE", f"{URL}/storage/v1/object/uploads", json={"prefixes": [p for p in (job["input_path"], job.get("ref_path"), job.get("mask_path")) if p]})
    print(f"job {job['id']} done in {time.time()-t0:.1f}s", flush=True)


def run(engines, idle_exit=None):
    """Claim and process jobs. idle_exit=None -> run forever; else exit after that many idle seconds."""
    engine = importlib.import_module(f"engines.{engines[0]}")
    idle_since = time.time()
    last_clean = 0
    while True:
        try:
            rows = rpc("claim_job", p_engines=engines, p_worker=WORKER)
            job = rows[0] if rows else None
        except Exception:
            traceback.print_exc(); time.sleep(5); continue
        if not job:
            if idle_exit is not None and time.time() - idle_since > idle_exit:
                return
            if time.time() - last_clean > 1800:
                last_clean = time.time()
                try: janitor(); janitor_analyses()
                except Exception: traceback.print_exc()
            time.sleep(2); continue
        idle_since = time.time()
        try:
            process(job, engine)
        except Exception as e:
            traceback.print_exc()
            try: rpc("fail_job", p_id=job["id"], p_error=str(e)[:200])
            except Exception: traceback.print_exc()
            try: http.request("DELETE", f"{URL}/storage/v1/object/uploads", json={"prefixes": [p for p in (job["input_path"], job.get("ref_path"), job.get("mask_path")) if p]})
            except Exception: traceback.print_exc()
        idle_since = time.time()
