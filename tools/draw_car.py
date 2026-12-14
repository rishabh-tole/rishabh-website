"""Turn hand-placed curves into a clean line drawing of a car.

  python tools/draw_car.py curves.json photo.png mask.png name [--preview out.png]

photo.png and mask.png are the car cropped the way trace_car.py crops it, at 2 pixels
per drawing unit (the drawing is 1400 units wide). curves.json holds:

  {"curves": [{"p": [[x, y], ...], "closed": false, "snap": 4, "cls": "s"}, ...],
   "outline": {"cut": [[cx, cy, rx, ry, deg, k], ...]},
   "wheels":  [{"e": [cx, cy, rx, ry, deg], "curves": [{"p": [[u, v], ...]}, ...]}]}

Each curve is a few points placed by eye. The tool runs a smooth curve through them,
then nudges it onto the strongest edge in the photo within `snap` units (0 = leave it),
smoothing the nudges so the line never wobbles. The outline comes from the mask, cut
where it runs round the tyres (the ellipses scaled by k). Wheel curves are in the
wheel's own unit circle, so the page can turn them about the axle; they are written
into data-wheel-art rather than the SVG.
"""
import json, math, sys
from pathlib import Path

import cv2
import numpy as np

PX = 2.0            # pixels per drawing unit in the inputs
STEP = 1.5          # sample spacing along a curve, drawing units


def catmull(pts, closed, step=STEP):
    """Centripetal Catmull-Rom through pts, sampled about every `step` units."""
    P = [np.array(p, float) for p in pts]
    if len(P) < 2:
        return np.array(P)
    if closed:
        P = [P[-1]] + P + [P[0], P[1]]
    else:
        P = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** .5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** .5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** .5
        n = max(2, int(np.linalg.norm(p2 - p1) / step))
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    if not closed:
        out.append(P[-2])
    return np.array(out)


def blur1(a, sigma, closed):
    """Gaussian smoothing along a sequence (works on 1-D or N-by-2 arrays)."""
    if sigma <= 0 or len(a) < 3:
        return a
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    a = np.asarray(a, float)
    two = a.ndim == 2
    cols = a.T if two else a[None]
    res = []
    for c in cols:
        if closed:
            pad = np.concatenate([c[-r:], c, c[:r]])
        else:
            pad = np.concatenate([np.full(r, c[0]), c, np.full(r, c[-1])])
        res.append(np.convolve(pad, k, mode="valid"))
    res = np.array(res)
    return res.T if two else res[0]


def normals(pts, closed):
    d = np.gradient(pts, axis=0) if not closed else (np.roll(pts, -1, 0) - np.roll(pts, 1, 0))
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


def snap(pts, closed, r, mag):
    """Move each sample along its normal to the strongest edge within r units, then
    smooth the moves heavily so the line stays a clean curve."""
    if r <= 0 or len(pts) < 4:
        return pts
    h, w = mag.shape
    nrm = normals(pts, closed)
    offs = np.arange(-r, r + 1e-6, 0.25)
    best = np.zeros(len(pts))
    for i, (p, n) in enumerate(zip(pts, nrm)):
        q = (p[None] + offs[:, None] * n[None]) * PX
        xs = np.clip(q[:, 0], 0, w - 1).astype(int)
        ys = np.clip(q[:, 1], 0, h - 1).astype(int)
        m = mag[ys, xs] * (1 - 0.35 * np.abs(offs) / r)   # prefer what was placed
        best[i] = offs[int(np.argmax(m))]
    k = 4
    med = np.array([np.median(np.take(best, range(i - k, i + k + 1), mode="wrap" if closed else "clip")) for i in range(len(best))])
    med = blur1(med, 8, closed)
    return pts + med[:, None] * nrm


def rdp(pts, eps):
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    d = b - a
    n = math.hypot(*d) or 1
    dist = np.abs(d[0] * (pts[1:-1, 1] - a[1]) - d[1] * (pts[1:-1, 0] - a[0])) / n
    i = int(np.argmax(dist)) + 1
    if dist[i - 1] <= eps:
        return np.array([a, b])
    return np.vstack([rdp(pts[:i + 1], eps)[:-1], rdp(pts[i:], eps)])


def to_path(pts, closed, eps=0.35):
    """A polyline as a smooth cubic path (Catmull-Rom through simplified points)."""
    pts = np.asarray(pts)
    if closed:   # simplify each half, so the loop does not collapse to a point
        h = len(pts) // 2
        s = np.vstack([rdp(pts[:h + 1], eps)[:-1], rdp(np.vstack([pts[h:], pts[:1]]), eps)[:-1]])
    else:
        s = rdp(pts, eps)
    n = len(s)
    if n < 2:
        return ""
    f = lambda p: f"{p[0]:.1f} {p[1]:.1f}"
    get = (lambda i: s[i % n]) if closed else (lambda i: s[min(max(i, 0), n - 1)])
    d = "M" + f(s[0])
    for i in range(n if closed else n - 1):
        p0, p1, p2, p3 = get(i - 1), get(i), get(i + 1), get(i + 2)
        c1 = p1 + (p2 - p0) / 6
        c2 = p2 - (p3 - p1) / 6
        d += f"C{f(c1)} {f(c2)} {f(p2)}"
    return d + ("Z" if closed else "")


def in_ellipse(p, e, k):
    cx, cy, rx, ry, deg = e[:5]
    a = math.radians(deg)
    dx, dy = p[0] - cx, p[1] - cy
    u = (dx * math.cos(a) + dy * math.sin(a)) / (rx * k)
    v = (-dx * math.sin(a) + dy * math.cos(a)) / (ry * k)
    return u * u + v * v < 1


def outline(mask, cuts, drop=()):
    """The car's silhouette from the mask, smoothed, and cut where it runs round tyres."""
    m = cv2.GaussianBlur(mask, (0, 0), 2.5)
    cs, _ = cv2.findContours((m > 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float) / PX
    # resample evenly, then smooth
    seg = np.linalg.norm(np.diff(c, axis=0, append=c[:1]), axis=1)
    t = np.concatenate([[0], np.cumsum(seg)])
    L = t[-1]
    s = np.arange(0, L, STEP)
    cc = np.vstack([c, c[:1]])
    pts = np.stack([np.interp(s, t, cc[:, 0]), np.interp(s, t, cc[:, 1])], 1)
    pts = blur1(pts, 6, True)
    if not cuts and not drop:
        return [(pts, True)]
    inside = np.array([any(in_ellipse(p, e, e[5]) for e in cuts)
                       or any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b in drop) for p in pts])
    if not inside.any():
        return [(pts, True)]
    i0 = int(np.argmax(inside))
    pts, inside = np.roll(pts, -i0, 0), np.roll(inside, -i0)
    runs, cur = [], []
    for p, ins in zip(pts, inside):
        if ins:
            if len(cur) > 10:
                runs.append((np.array(cur), False))
            cur = []
        else:
            cur.append(p)
    if len(cur) > 10:
        runs.append((np.array(cur), False))
    return runs


def main(spec_path, photo_path, mask_path, name, *rest):
    spec = json.load(open(spec_path))
    preview = rest[rest.index("--preview") + 1] if "--preview" in rest else None
    photo = cv2.imread(photo_path)
    mask = cv2.imread(mask_path, 0)
    gray = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    W, H = photo.shape[1] / PX, photo.shape[0] / PX

    paths = []   # (d, cls)
    lines = []   # polylines, for the preview
    if "outline" in spec:
        for pts, closed in outline(mask, spec["outline"].get("cut", []), spec["outline"].get("drop", [])):
            paths.append((to_path(pts, closed), "s"))
            lines.append((pts, closed))
    for c in spec["curves"]:
        closed = c.get("closed", False)
        pts = catmull(c["p"], closed)
        pts = snap(pts, closed, c.get("snap", 3), mag)
        pts = blur1(pts, c.get("smooth", 2.5), closed)
        paths.append((to_path(pts, closed), c.get("cls", "")))
        lines.append((pts, closed))

    # Wheels: curves in each wheel's unit circle, snapped in the unwarped wheel image.
    art = []
    for wh in spec.get("wheels", []):
        cx, cy, rx, ry, deg = wh["e"]
        a = math.radians(deg)
        co, si = math.cos(a), math.sin(a)
        N, R = 900, 1.4
        u, v = np.meshgrid(np.linspace(-R, R, N), np.linspace(-R, R, N))
        mx = ((cx + rx * u * co - ry * v * si) * PX).astype(np.float32)
        my = ((cy + rx * u * si + ry * v * co) * PX).astype(np.float32)
        flat = cv2.remap(mag, mx, my, cv2.INTER_LINEAR)
        sc = N / (2 * R)          # flat-image pixels per unit-circle unit
        out = []
        for c in wh["curves"]:
            closed = c.get("closed", False)
            if c.get("sharp"):   # straight segments with crisp corners
                P0 = np.array(c["p"], float)
                pts = np.vstack([np.linspace(P0[i], P0[i + 1], 12, endpoint=False) for i in range(len(P0) - 1)] + [P0[-1:]])
            else:
                pts = catmull(c["p"], closed, step=0.012)
            if c.get("snap", 0.03) > 0:
                # snap in flat-image coordinates (scaled so PX maps units->pixels)
                q = (pts + R) * sc / PX
                q = snap(q, closed, c.get("snap", 0.03) * sc / PX, flat)
                pts = q * PX / sc - R
            if not c.get("sharp"):
                pts = blur1(pts, 1.5, closed)
            if closed:   # simplify each half, so the loop does not collapse
                h = len(pts) // 2
                s = np.vstack([rdp(pts[:h + 1], 0.004)[:-1], rdp(np.vstack([pts[h:], pts[:1]]), 0.004)[:-1]])
            else:
                s = rdp(pts, 0.004)
            out.append({"p": [[round(x, 4), round(y, 4)] for x, y in s], "closed": closed, "cls": c.get("cls", ""), "still": c.get("still", 0)})
            P = np.stack([cx + rx * pts[:, 0] * co - ry * pts[:, 1] * si, cy + rx * pts[:, 0] * si + ry * pts[:, 1] * co], 1)
            lines.append((P, closed))
        art.append({"e": wh["e"], "lines": out})

    root = Path(__file__).resolve().parent.parent / "assets" / "cars"
    body = "\n".join(f'<path d="{d}"' + (f' class="{k}"' if k else "") + "/>" for d, k in paths if d)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" fill="none" '
           f'stroke-linecap="round" stroke-linejoin="round">\n{body}\n</svg>\n')
    (root / f"{name}.svg").write_text(svg)
    if art:
        (root / f"{name}.wheels.json").write_text(json.dumps(art, separators=(",", ":")))
    print(f"{name}: {len(paths)} lines, {sum(len(w['lines']) for w in art)} wheel lines, {W:.0f}x{H:.0f}")

    if preview:
        z = 1.5
        base = cv2.resize(photo, (round(W * z), round(H * z)))
        base = (base * 0.45).astype(np.uint8)
        ink = np.zeros_like(base)
        for pts, closed in lines:
            p = np.round(np.asarray(pts) * z).astype(np.int32)
            cv2.polylines(base, [p], closed, (60, 60, 255), 1, cv2.LINE_AA)
            cv2.polylines(ink, [p], closed, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(preview, np.vstack([ink, base]))


if __name__ == "__main__":
    main(*sys.argv[1:])
