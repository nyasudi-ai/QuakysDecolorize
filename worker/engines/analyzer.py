"""Photo analyser (CPU, a few seconds). Measures the photo and the optional colour reference,
then proposes a plan: which steps to run and with which settings, each with a plain-language reason.
analyze(data, ref=None) -> report: dict
Everything here is rules over measured numbers, so every suggestion is explainable and can be tuned from benchmark data."""
import io, math, os
import numpy as np
import cv2
from PIL import Image, ImageOps

AN_SIDE = int(os.getenv("ANALYZE_SIDE", "1024"))
YUNET = os.getenv("YUNET_PATH", "/models/yunet.onnx")


def _load(b, side=AN_SIDE):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")
    W, H = im.size
    s = min(1.0, side / max(W, H))
    small = im.resize((max(8, round(W * s)), max(8, round(H * s))), Image.LANCZOS) if s < 1 else im
    return np.ascontiguousarray(np.asarray(small)), (W, H)


def _colour_stats(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    chroma = np.hypot(a, b)
    mean_c, p95 = float(chroma.mean()), float(np.percentile(chroma, 95))
    sel = chroma > 3
    conc = 0.0                                   # how single-hued the picture is (1 = one tint, e.g. sepia)
    if sel.sum() > 200:
        ang = np.arctan2(b[sel], a[sel])
        conc = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean()))
    mono = mean_c < 8 and p95 < 24
    toned = (not mono) and mean_c < 26 and conc > 0.9
    R, G, B = [rgb[..., i].astype(np.float32) for i in range(3)]
    rg, yb = R - G, 0.5 * (R + G) - B
    colourful = float(math.hypot(rg.std(), yb.std()) + 0.3 * math.hypot(rg.mean(), yb.mean()))
    return dict(mean_chroma=round(mean_c, 1), mono=bool(mono), toned=bool(toned), colourfulness=round(colourful, 1))


def _tone_noise_blur(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    p1, p99 = np.percentile(g, [1, 99])
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(g.astype(np.float32), -1, k)
    h, w = g.shape
    sigma = float(np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6.0 * max(1, (w - 2) * (h - 2))))
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    return g, dict(range=round(float(p99 - p1), 1), faded=bool(p99 - p1 < 170), noise=round(sigma, 2), sharp=round(blur, 1))


DETECTOR = ["none"]


def _faces(rgb):
    h, w = rgb.shape[:2]
    DETECTOR[0] = "none"
    try:
        if os.path.exists(YUNET):
            det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), 0.5, 0.3, 5000)
            _, f = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            DETECTOR[0] = "yunet"
            return [] if f is None else [(float(x[0]), float(x[1]), float(x[2]), float(x[3])) for x in f]
    except Exception:
        pass
    try:   # fallback: classic detector that ships with OpenCV
        casc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        g = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if casc.empty():
            return []
        r = casc.detectMultiScale(g, 1.1, 5, minSize=(max(24, w // 40),) * 2)
        DETECTOR[0] = "haar"
        return [tuple(map(float, x)) for x in r]
    except Exception:
        return []


def _match(src_rgb, ref_rgb):
    """Is the reference a photo of the same scene? ORB features + RANSAC homography, reference -> photo."""
    out = dict(inliers=0, ratio=0.0, coverage=0.0, same_scene=False)
    try:
        cl = cv2.createCLAHE(2.0, (8, 8))
        sg = cl.apply(cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY))
        rg = cl.apply(cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY))
        orb = cv2.ORB_create(3000)
        k1, d1 = orb.detectAndCompute(sg, None)
        k2, d2 = orb.detectAndCompute(rg, None)
        if d1 is None or d2 is None or len(k1) < 30 or len(k2) < 30:
            return out
        raw = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d2, d1, k=2)
        good = [m[0] for m in raw if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 12:
            return out
        a = np.float32([k2[m.queryIdx].pt for m in good])
        b = np.float32([k1[m.trainIdx].pt for m in good])
        Hm, msk = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
        if Hm is None:
            return out
        inl = int(msk.sum())
        rh, rw = rg.shape
        poly = cv2.perspectiveTransform(np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]]).reshape(-1, 1, 2), Hm).reshape(-1, 2)
        sh, sw = sg.shape
        rect = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
        area, _ = cv2.intersectConvexConvex(rect, poly.astype(np.float32))
        cov = max(0.0, min(1.0, float(area) / (sw * sh)))
        out.update(inliers=inl, ratio=round(inl / len(good), 2), coverage=round(cov, 2))
        out["same_scene"] = bool(inl >= 25 and inl / len(good) >= 0.3 and cov >= 0.25)
    except Exception:
        pass
    return out


def analyze(data: bytes, ref: bytes | None = None):
    rgb, (W, H) = _load(data)
    g, tn = _tone_noise_blur(rgb)
    col = _colour_stats(rgb)
    faces = _faces(rgb)
    sc = max(W, H) / max(rgb.shape[:2])          # analysis pixels -> original pixels
    face_px = [round(fw * sc) for (_, _, fw, _) in faces]

    src = dict(w=W, h=H, **col, **tn, faces=len(faces), face_px=face_px, detector=DETECTOR[0])
    rep = dict(version=1, source=src, reference=None)
    reasons, steps = [], []
    needs_colour = col["mono"] or col["toned"]

    # ---- reference
    r = None
    if ref:
        try:
            rrgb, (rW, rH) = _load(ref)
            rcol = _colour_stats(rrgb)
            r = dict(w=rW, h=rH, mono=rcol["mono"], colourfulness=rcol["colourfulness"])
            r.update(_match(rgb, rrgb) if not rcol["mono"] else dict(same_scene=False, inliers=0, ratio=0.0, coverage=0.0))
        except Exception:
            r = None
        rep["reference"] = r

    # ---- 2. faces
    if DETECTOR[0] == "none":
        reasons.append("I could not check for faces. If people are in the photo and look soft, tick Restore faces.")
    elif faces:
        small = min(face_px) < 300
        weak = tn["faded"] or tn["sharp"] < 60 or tn["noise"] > 4
        if small or weak:
            steps.append("face")
            why = "small" if small else "soft or faded"
            reasons.append(f"{len(faces)} face{'s' if len(faces) > 1 else ''} found, and they look {why}. Face restoration will help.")
        else:
            reasons.append(f"{len(faces)} face{'s' if len(faces) > 1 else ''} found, already sharp, so I skipped face restoration to keep them authentic.")

    # ---- 3. colour
    plan = dict(style="auto", strength=80, aligned=False, scale=4)
    if needs_colour:
        if r and not r["mono"] and r["same_scene"]:
            plan.update(style="exact", aligned=True, strength=95 if r["coverage"] >= 0.6 else 85)
            steps.append("exact")
            reasons.append(f"The reference shows the same scene (match {int(r['coverage']*100)}%). Exact Restore copies its real colours into your photo.")
        else:
            steps.append("old" if (tn["faded"] or tn["noise"] > 6) else "auto")
            plan["style"] = steps[-1]
            if r and r["mono"]:
                reasons.append("The reference is black-and-white, so I ignored it.")
            elif r:
                plan["strength"] = 60
                reasons.append("The reference is a different scene, so it will guide the colours gently (60%) instead of copying them.")
            reasons.append("Black-and-white or toned photo: colorize" + (", with the faded-photo style because contrast is low." if plan["style"] == "old" else "."))
    else:
        reasons.append("This photo already has colour, so I did not add Colorize.")

    # ---- 4. enlarge
    long_side = max(W, H)
    if long_side < 2000:
        plan["scale"] = 4 if long_side < 1000 else 2
        steps.append("upscale")
        reasons.append(f"The photo is small ({W}×{H}). Enlarge {plan['scale']}× for print or zoom.")

    # scratches: no reliable automatic detector (tested: ~0.2% false marks on clean photos, ~50% recall),
    # so this step is never auto-picked and no mask is drawn. The person decides and paints.
    reasons.append("Scratches and dust: I cannot detect them reliably yet, so I never remove anything automatically. Tick Remove scratches and paint over any you see.")
    if not steps:
        reasons.append("This photo looks good as it is. Pick a step yourself if you still want one.")
    plan["steps"] = steps
    plan["credits"] = len(steps)
    rep.update(plan=plan, reasons=reasons)

    return rep
