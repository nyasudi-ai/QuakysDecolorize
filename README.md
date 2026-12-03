# qualys-colorize

web (Vercel) -> Supabase (auth, credits, storage, `submit` function, `jobs` queue) -> worker (your server, pulls jobs) -> result back to Supabase.

1. Supabase: new project, enable Anonymous sign-ins. Fill `web/config.js` (URL + publishable key).
2. GitHub secrets: SUPABASE_ACCESS_TOKEN, SUPABASE_DB_PASSWORD, SUPABASE_PROJECT_REF. Run the `deploy-supabase` action.
3. Worker (any Linux box with Docker): copy `.env.example` to `.env`, fill it, then `docker compose up -d --build`.
4. Vercel: import repo, Root Directory `web`.

Better model: run `tools/export_ddcolor_onnx.py` once, host the .onnx, set `MODEL_URL` in `.env`.
DeOldify (experimental): build `worker/Dockerfile.deoldify`, run with ENGINES=deoldify, set DEOLDIFY_ENABLED=1 as a Supabase function secret.
