import importlib, os, time, traceback, uuid, datetime
import httpx

URL = os.environ["SUPABASE_URL"].rstrip("/")
KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]
ENGINES = os.getenv("ENGINES", "ddcolor").split(",")
WORKER = os.getenv("WORKER_ID", uuid.uuid4().hex[:8])
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "7"))

http = httpx.Client(timeout=180, headers={"apikey": KEY, "Authorization": f"Bearer {KEY}"})
engine = importlib.import_module(f"engines.{ENGINES[0]}")


def rpc(name, **kw):
    r = http.post(f"{URL}/rest/v1/rpc/{name}", json=kw)
    r.raise_for_status()
    return r.json()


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


def process(job):
    t0 = time.time()
    r = http.get(f"{URL}/storage/v1/object/uploads/{job['input_path']}")
    r.raise_for_status()
    png = engine.colorize(r.content, job["kind"])
    out = f"{job['user_id']}/{job['id']}.png"
    r = http.post(f"{URL}/storage/v1/object/results/{out}", content=png,
                  headers={"Content-Type": "image/png", "x-upsert": "true"})
    r.raise_for_status()
    rpc("complete_job", p_id=job["id"], p_path=out)
    http.request("DELETE", f"{URL}/storage/v1/object/uploads", json={"prefixes": [job["input_path"]]})
    print(f"job {job['id']} done in {time.time()-t0:.1f}s", flush=True)


last_clean = 0
print(f"worker {WORKER} polling for {ENGINES}", flush=True)
while True:
    try:
        rows = rpc("claim_job", p_engines=ENGINES, p_worker=WORKER)
        job = rows[0] if rows else None
    except Exception:
        traceback.print_exc(); time.sleep(5); continue
    if not job:
        if time.time() - last_clean > 1800:
            last_clean = time.time()
            try: janitor()
            except Exception: traceback.print_exc()
        time.sleep(1.5); continue
    try:
        process(job)
    except Exception as e:
        traceback.print_exc()
        try: rpc("fail_job", p_id=job["id"], p_error=str(e)[:200])
        except Exception: traceback.print_exc()
