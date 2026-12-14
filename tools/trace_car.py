"""Trace a car photo into clean line art for the site.

The car is cut from its background with a mask (made once with rembg). Then:
  1. The photo is flattened with L0 smoothing, which wipes out soft gradients
     (reflections, sky in the paint) and keeps hard boundaries: panel gaps,
     glass, lights, intakes, arches.
  2. Canny finds those boundaries; they are linked into strokes, and only long,
     high-contrast strokes are kept.
  3. The mask's outline becomes the silhouette.
Nothing is traced inside the wheels: the page draws those itself so they can turn.

Writes assets/cars/<name>.svg (one <path> per stroke, silhouette first, then longest
first, for the draw-on animation) and assets/cars/<name>.webp (the car in grayscale
on black, for the lens).

  python tools/trace_car.py photo.jpg mask.png name [--wheels JSON] [--erase JSON] [x0,y0,x1,y1 ...]

Needs opencv-contrib-python-headless, NumPy and Pillow. Coordinates are drawing
units (the SVG is 1400 wide). --wheels takes the same [cx, cy, rx, ry, deg] list as
the page's data-wheels; --erase takes [[x0, y0, x1, y1], ...] boxes whose strokes are
dropped if they lie mostly inside one (reflections in glass, stickers); the plain
boxes are painted flat before tracing (number plates).
"""

import json, math, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

OUT_W = 1400        # drawing units
WORK_W = 2100       # pixels the photo is traced at
L0_LAMBDA = 0.011   # flattening strength
CANNY = (28, 70)
MIN_LEN = 34        # drawing units; shorter strokes are dropped
KEEP = 0.45         # drop the weakest share of strokes by edge contrast...
KEEP_LONG = 150     # ...unless they are at least this long
TYRE = 1.3          # the wheel ellipses are the rims; the tyre reaches about this far
LENS_W = 3200


def simplify(pts, eps):
    """Ramer-Douglas-Peucker."""
    if len(pts) < 3:
        return pts
    a, b = np.array(pts[0]), np.array(pts[-1])
    d = b - a
    n = math.hypot(*d) or 1
    dist = [abs(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / n for p in pts[1:-1]]
    i = int(np.argmax(dist)) + 1
    if dist[i - 1] <= eps:
        return [pts[0], pts[-1]]
    return simplify(pts[:i + 1], eps)[:-1] + simplify(pts[i:], eps)


def smooth(pts, closed, rounds=2):
    """Chaikin corner cutting."""
    for _ in range(rounds):
        out = [] if closed else [pts[0]]
        n = len(pts) if closed else len(pts) - 1
        for i in range(n):
            (ax, ay), (bx, by) = pts[i], pts[(i + 1) % len(pts)]
            out += [(ax * .75 + bx * .25, ay * .75 + by * .25), (ax * .25 + bx * .75, ay * .25 + by * .75)]
        pts = out if closed else out + [pts[-1]]
    return pts


def length(pts):
    return sum(math.dist(pts[i - 1], pts[i]) for i in range(1, len(pts)))


def link(edge):
    """Walk a 1-px edge map into strokes. Starts from loose ends, follows the straightest
    neighbour, and lets side branches start strokes of their own."""
    h, w = edge.shape
    on = edge > 0
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def around(y, x):
        return [(y + dy, x + dx) for dy, dx in nb if 0 <= y + dy < h and 0 <= x + dx < w and on[y + dy, x + dx]]

    pix = list(zip(*np.nonzero(on)))
    ends = [p for p in pix if len(around(*p)) == 1]
    seen = np.zeros_like(on)
    strokes = []
    for start in ends + pix:
        if seen[start]:
            continue
        seen[start] = True
        chain, cur, step = [start], start, (0, 0)
        while True:
            opts = [p for p in around(*cur) if not seen[p]]
            if not opts:
                break
            opts.sort(key=lambda p: -((p[0] - cur[0]) * step[0] + (p[1] - cur[1]) * step[1]))
            nxt = opts[0]
            seen[nxt] = True
            step = (nxt[0] - cur[0], nxt[1] - cur[1])
            chain.append(nxt)
            cur = nxt
        strokes.append([(x + .5, y + .5) for y, x in chain])
    return strokes


def blank(img, boxes, k):
    """Paint each box (drawing units, scaled by k) with the median colour of its rim."""
    a = img.copy()
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = (round(v * k) for v in (x0, y0, x1, y1))
        rim = np.concatenate([a[y0, x0:x1], a[y1 - 1, x0:x1], a[y0:y1, x0], a[y0:y1, x1 - 1]])
        a[y0:y1, x0:x1] = np.median(rim, axis=0)
    return a


def main(photo_path, mask_path, name, *rest):
    out = Path(__file__).resolve().parent.parent / "assets" / "cars"
    wheels, erase, boxes, rest = [], [], [], list(rest)
    while rest:
        a = rest.pop(0)
        if a == "--wheels":
            wheels = json.loads(rest.pop(0))
        elif a == "--erase":
            erase = json.loads(rest.pop(0))
        else:
            boxes.append(tuple(float(v) for v in a.split(",")))

    photo = cv2.imread(str(photo_path))
    mask = cv2.resize(cv2.imread(str(mask_path), 0), (photo.shape[1], photo.shape[0]))
    ys, xs = np.nonzero(mask > 128)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = round(0.04 * (x1 - x0))
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(photo.shape[1], x1 + pad), min(photo.shape[0], y1 + pad)
    photo, mask = photo[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    full = photo.shape[1]
    if boxes:
        photo = blank(photo, boxes, full / OUT_W)

    k = WORK_W / full
    img = cv2.resize(photo, (WORK_W, round(photo.shape[0] * k)), interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    h, w = m.shape
    to_units = OUT_W / WORK_W

    flat = cv2.ximgproc.l0Smooth(img, None, L0_LAMBDA, 2.0)
    gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
    edge = cv2.Canny(gray, *CANNY, L2gradient=True)
    contrast = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))

    # Only inside the car, a little in from its outline (the outline is drawn separately).
    keep = cv2.erode((m > 128).astype(np.uint8), np.ones((9, 9), np.uint8))
    for cx, cy, rx, ry, deg in wheels:     # the page draws the wheels
        c = (round(cx / to_units), round(cy / to_units))
        ax = (round(rx * TYRE / to_units), round(ry * TYRE / to_units))
        cv2.ellipse(keep, c, ax, deg, 0, 360, 0, -1)
    edge[keep == 0] = 0

    strokes = []
    for s in link(edge):
        u = [(x * to_units, y * to_units) for x, y in s]
        L = length(u)
        if L < MIN_LEN:
            continue
        if any(sum(e[0] <= x <= e[2] and e[1] <= y <= e[3] for x, y in u) > .6 * len(u) for e in erase):
            continue
        c = float(np.mean([contrast[min(h - 1, int(y)), min(w - 1, int(x))] for x, y in s]))
        strokes.append((u, L, c))
    if len(strokes) > 8:
        cut = np.quantile([c for _, _, c in strokes], 1 - KEEP)
        strokes = [s for s in strokes if s[2] >= cut or s[1] >= KEEP_LONG]

    paths = []
    sil, _ = cv2.findContours((cv2.GaussianBlur(m, (0, 0), 3) > 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    def in_wheel(x, y):
        for cx, cy, rx, ry, deg in wheels:
            a = math.radians(deg); dx, dy = x - cx, y - cy
            u, v = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
            if (u / (rx * TYRE)) ** 2 + (v / (ry * TYRE)) ** 2 < 1:
                return True
        return False

    for c in sil:
        u = [(float(x) * to_units, float(y) * to_units) for x, y in c[:, 0, :]]
        if length(u) < 300:
            continue
        if not any(in_wheel(*q) for q in u):
            paths.append((smooth(simplify(u, .7), True, 3), True, 1e9))
            continue
        # The outline runs round the tyres; the page draws those, so cut it there.
        i0 = next(i for i, q in enumerate(u) if in_wheel(*q))
        u = u[i0:] + u[:i0]
        run = []
        for q in u + [u[0]]:
            if in_wheel(*q):
                if length(run) > 40:
                    paths.append((smooth(simplify(run, .7), False, 3), True, 1e9 - len(paths)))
                run = []
            else:
                run.append(q)
    for u, L, _ in strokes:
        paths.append((smooth(simplify(u, .6), False, 2), False, L))
    paths.sort(key=lambda p: -p[2])

    H = round(h * to_units)
    els = []
    for pts, closed, _ in paths:
        ax, ay = pts[0]
        step = " ".join(f"{bx - px:.1f} {by - py:.1f}" for (px, py), (bx, by) in zip(pts, pts[1:]))
        cls = ' class="s"' if closed else ""
        shut = closed and math.dist(pts[0], pts[-1]) < 3
        els.append(f'<path{cls} d="M{ax:.1f} {ay:.1f}l{step}{"z" if shut else ""}"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {OUT_W} {H}" fill="none" stroke="#fff" '
           f'stroke-linejoin="round" stroke-linecap="round">{"".join(els)}</svg>\n')
    (out / f"{name}.svg").write_text(svg)

    g = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32) * (mask.astype(np.float32) / 255)
    car = Image.fromarray(g.astype(np.uint8))
    if car.width > LENS_W:
        car = car.resize((LENS_W, round(car.height * LENS_W / car.width)), Image.LANCZOS)
    car.save(out / f"{name}.webp", quality=80)
    print(f"{name}: {len(paths)} lines, {OUT_W}x{H}, svg {len(svg) // 1024} KB")


if __name__ == "__main__":
    main(*sys.argv[1:])
