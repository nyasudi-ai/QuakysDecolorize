import { createClient } from "jsr:@supabase/supabase-js@2";

const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const json = (o: unknown, status = 200) =>
  new Response(JSON.stringify(o), { status, headers: { ...cors, "Content-Type": "application/json" } });

const MAX_BYTES = 12 * 1024 * 1024;
const MAX_ACTIVE = 3;
const KINDS = ["auto", "old", "vivid"];
// Set to your Modal kick URL after the first Modal deploy (the sweep job covers it if empty).
const KICK_URL = Deno.env.get("KICK_URL") || "";

function looksLikeImage(b: Uint8Array) {
  const jpeg = b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff;
  const png = b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47;
  const webp = b[0] === 0x52 && b[1] === 0x49 && b[2] === 0x46 && b[3] === 0x46 &&
    b[8] === 0x57 && b[9] === 0x45 && b[10] === 0x42 && b[11] === 0x50;
  return jpeg || png || webp;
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

  const form = await req.formData().catch(() => null);
  const img = form?.get("image");
  if (!(img instanceof File)) return json({ error: "No image received." }, 400);
  if (img.size > MAX_BYTES) return json({ error: "Image is too large (max 12 MB)." }, 413);
  const bytes = new Uint8Array(await img.arrayBuffer());
  if (!looksLikeImage(bytes)) return json({ error: "Unsupported file. Use JPEG, PNG or WebP." }, 415);

  let kind = String(form!.get("kind") ?? "auto");
  if (!KINDS.includes(kind)) kind = "auto";
  const engine = kind === "vivid" && Deno.env.get("DEOLDIFY_ENABLED") === "1" ? "deoldify" : "ddcolor";

  const admin = createClient(url, Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!);

  const { count } = await admin.from("jobs").select("id", { count: "exact", head: true })
    .eq("user_id", user.id).in("status", ["queued", "processing"]);
  if ((count ?? 0) >= MAX_ACTIVE) return json({ error: "Too many photos in progress. Wait for one to finish." }, 429);

  const { data: ok, error: cErr } = await admin.rpc("consume_credit", { p_user: user.id });
  if (cErr) return json({ error: "Could not check credits." }, 500);
  if (!ok) return json({ error: "No credits left." }, 402);

  const id = crypto.randomUUID();
  const input_path = `${user.id}/${id}.jpg`;
  const refund = async (msg: string) => {
    await admin.rpc("add_credit", { p_user: user.id });
    return json({ error: msg }, 500);
  };

  const up = await admin.storage.from("uploads").upload(input_path, bytes, { contentType: img.type || "image/jpeg" });
  if (up.error) return await refund("Upload failed. Try again.");
  const ins = await admin.from("jobs").insert({ id, user_id: user.id, kind, engine, input_path });
  if (ins.error) {
    await admin.storage.from("uploads").remove([input_path]);
    return await refund("Could not queue the photo. Try again.");
  }
  if (KICK_URL) {
    // deno-lint-ignore no-explicit-any
    (globalThis as any).EdgeRuntime?.waitUntil(fetch(KICK_URL, { method: "POST" }).catch(() => {}));
  }
  return json({ id, engine });
});
