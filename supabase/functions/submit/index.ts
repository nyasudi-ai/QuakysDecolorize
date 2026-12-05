import { createClient } from "jsr:@supabase/supabase-js@2";

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const json = (o: unknown, status = 200) =>
  new Response(JSON.stringify(o), { status, headers: { ...cors, "Content-Type": "application/json" } });

const MAX_BYTES = 50 * 1024 * 1024;
const MAX_ACTIVE = 3;
const KINDS = ["auto", "old", "vivid", "exact", "upscale", "inpaint", "restore"];
const ENGINE: Record<string, string> = {
  auto: "ddcolor", old: "ddcolor", vivid: "ddcolor", exact: "ddcolor",
  upscale: "realesrgan", inpaint: "lama", restore: "diffbir",
};
const KICK_URL = Deno.env.get("KICK_URL") || "";
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

function looksLikeImage(b: Uint8Array) {
  const jpeg = b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;
  const png = b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47;
  const webp = b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 &&
    b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50;
  return jpeg || png || webp;
}

// deno-lint-ignore no-explicit-any
function cleanOptions(o: any) {
  const out: Record<string, unknown> = {};
  if (!o || typeof o !== "object") return out;
  if (o.strength !== undefined) out.strength = Math.max(0, Math.min(100, Number(o.strength) || 0));
  if (o.aligned) out.aligned = 1;
  if (o.scale !== undefined) out.scale = Number(o.scale) === 2 ? 2 : 4;
  if (typeof o.luma === "string" && /^[a-z_]{1,16}$/.test(o.luma)) out.luma = o.luma;
  return out;
}

async function head(admin: ReturnType<typeof createClient>, path: string): Promise<Uint8Array | null> {
  const s = await admin.storage.from("uploads").createSignedUrl(path, 60);
  if (s.error || !s.data) return null;
  const res = await fetch(s.data.signedUrl, { headers: { Range: "bytes=0-15" } });
  if (!res.ok || !res.body) return null;
  const reader = res.body.getReader();
  const { value } = await reader.read();
  await reader.cancel();
  return value ?? null;
}

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: cors });
  if (req.method !== "POST") return json({ error: "POST only" }, 405);

  const url = Deno.env.get("SUPABASE_URL")!;
  const userClient = createClient(url, Deno.env.get("SUPABASE_ANON_KEY")!, {
    global: { headers: { Authorization: req.headers.get("Authorization") ?? "" } },
  });
  const { data: { user } } = await userClient.auth.getUser();
  if (!user) return json({ error: "Please sign in again." }, 401);
  const admin = createClient(url, Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!);

  const ctype = req.headers.get("content-type") ?? "";
  const isJson = ctype.includes("application/json");

  // ---- step 1 (JSON): hand out signed upload URLs, no credit used yet ----
  // deno-lint-ignore no-explicit-any
  let body: any = null;
  if (isJson) {
    body = await req.json().catch(() => null);
    if (!body) return json({ error: "Bad request." }, 400);
    if (body.action === "init") {
      const roles: string[] = Array.isArray(body.roles) ? body.roles : [];
      if (!roles.includes("image") || roles.some((r) => !["image", "ref", "mask"].includes(r)) ||
          new Set(roles).size !== roles.length) return json({ error: "Bad request." }, 400);
      const id = crypto.randomUUID();
      const names: Record<string, string> = { image: `${id}.jpg`, ref: `${id}.ref`, mask: `${id}.mask.png` };
      const uploads: Record<string, { path: string; token: string }> = {};
      for (const r of roles) {
        const path = `${user.id}/${names[r]}`;
        const s = await admin.storage.from("uploads").createSignedUploadUrl(path);
        if (s.error || !s.data) return json({ error: "Could not prepare the upload. Try again." }, 500);
        uploads[r] = { path, token: s.data.token };
      }
      return json({ id, uploads });
    }
    if (body.action !== "commit") return json({ error: "Bad request." }, 400);
  }

  // ---- common: work out id, kind, options and which files exist ----
  let id: string, kind: string, options: Record<string, unknown>;
  let hasRef = false, hasMask = false;

  if (isJson) {
    id = String(body.id ?? "");
    if (!UUID.test(id)) return json({ error: "Bad request." }, 400);
    kind = KINDS.includes(String(body.kind)) ? String(body.kind) : "auto";
    options = cleanOptions(body.options);
    const roles: string[] = Array.isArray(body.roles) ? body.roles : [];
    hasRef = roles.includes("ref");
    hasMask = roles.includes("mask");
  } else {
    // legacy multipart path, kept so an old cached page still works
    const form = await req.formData().catch(() => null);
    const img = form?.get("image");
    if (!(img instanceof File)) return json({ error: "No image received." }, 400);
    id = crypto.randomUUID();
    kind = KINDS.includes(String(form!.get("kind") ?? "")) ? String(form!.get("kind")) : "auto";
    options = cleanOptions({
      strength: form!.get("strength") ?? undefined, aligned: form!.get("aligned"),
      scale: form!.get("scale") ?? undefined,
    });
    const put = async (name: string, f: FormDataEntryValue | null | undefined) => {
      if (!(f instanceof File)) return false;
      if (f.size > MAX_BYTES) return null;
      const r = await admin.storage.from("uploads").upload(`${user.id}/${name}`, new Uint8Array(await f.arrayBuffer()),
        { contentType: f.type || "application/octet-stream" });
      return r.error ? null : true;
    };
    const a = await put(`${id}.jpg`, img);
    if (a !== true) return json({ error: "Upload failed or file too large (max 50 MB)." }, 413);
    const rr = await put(`${id}.ref`, form!.get("ref"));
    const mm = await put(`${id}.mask.png`, form!.get("mask"));
    hasRef = rr === true; hasMask = mm === true;
  }

  const input_path = `${user.id}/${id}.jpg`;
  const ref_path = hasRef ? `${user.id}/${id}.ref` : null;
  const mask_path = hasMask ? `${user.id}/${id}.mask.png` : null;
  const all = [input_path, ref_path, mask_path].filter((p): p is string => !!p);
  const cleanup = async () => { await admin.storage.from("uploads").remove(all); };

  if (kind === "exact" && !hasRef) { await cleanup(); return json({ error: "Exact Restore needs a colour reference photo." }, 400); }
  if (kind === "inpaint" && !hasMask) { await cleanup(); return json({ error: "Paint over what you want removed first." }, 400); }

  // verify what was uploaded: exists, size, looks like an image
  for (const p of all) {
    const dir = p.slice(0, p.lastIndexOf("/")), file = p.slice(p.lastIndexOf("/") + 1);
    const l = await admin.storage.from("uploads").list(dir, { search: file, limit: 5 });
    // deno-lint-ignore no-explicit-any
    const o = l.data?.find((x: any) => x.name === file);
    if (!o) { await cleanup(); return json({ error: "Upload did not arrive. Try again." }, 400); }
    // deno-lint-ignore no-explicit-any
    const size = Number((o as any).metadata?.size ?? 0);
    if (size > MAX_BYTES) { await cleanup(); return json({ error: "File is too large (max 50 MB)." }, 413); }
    const h = await head(admin, p);
    if (!h || !looksLikeImage(h)) { await cleanup(); return json({ error: "Unsupported file. Use JPEG, PNG or WebP." }, 415); }
  }

  const engine = kind === "vivid" && Deno.env.get("DEOLDIFY_ENABLED") === "1" ? "deoldify" : ENGINE[kind];

  const { count } = await admin.from("jobs").select("id", { count: "exact", head: true })
    .eq("user_id", user.id).in("status", ["queued", "processing"]);
  if ((count ?? 0) >= MAX_ACTIVE) { await cleanup(); return json({ error: "Too many photos in progress. Wait for one to finish." }, 429); }

  const { data: ok, error: cErr } = await admin.rpc("consume_credit", { p_user: user.id });
  if (cErr) { await cleanup(); return json({ error: "Could not check credits." }, 500); }
  if (!ok) { await cleanup(); return json({ error: "No credits left." }, 402); }

  const ins = await admin.from("jobs").insert({ id, user_id: user.id, kind, engine, input_path, ref_path, mask_path, options });
  if (ins.error) {
    await cleanup();
    await admin.rpc("add_credit", { p_user: user.id });
    return json({ error: "Could not queue the photo. Try again." }, 500);
  }
  if (KICK_URL) {
    // deno-lint-ignore no-explicit-any
    (globalThis as any).EdgeRuntime?.waitUntil(fetch(KICK_URL, { method: "POST" }).catch(() => {}));
  }
  return json({ id, engine });
});
