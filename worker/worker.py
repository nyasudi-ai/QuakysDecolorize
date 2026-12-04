import os
from worker_core import run

ENGINES = os.getenv("ENGINES", "ddcolor").split(",")
print(f"worker polling for {ENGINES}", flush=True)
run(ENGINES)
