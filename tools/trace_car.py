"""Trace a car photo into Sobel line art for the site.

Adapted from sobl's tools/trace.py. The car is cut from its background with a mask
(made once with rembg), then three kinds of line are traced inside it:
  - the silhouette: the mask's outline
  - tone borders: the photo smoothed and split into a few tones, outlined where they meet
  - edges: Sobel gradient thinned to its crest, kept where it is strong and runs a long way
  - ribs: the centre of thin dark streaks (panel gaps, vents, spokes)

Writes assets/cars/<name>.svg (one <path> per line, longest first, for draw-on animation)
and assets/cars/<name>.webp (the car in grayscale on black, for the lens).

  python tools/trace_car.py photo.jpg mask.png name [x0,y0,x1,y1 ...]   (needs Pillow and NumPy)

Optional boxes, in drawing units (the SVG's 1400-wide space), are painted flat before
tracing: use them to blank out number plates.
"""

import math, sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

WORK_W = 1400
TONE_BLUR, TONES, TONE_MIN = 5.0, 2, 320
EDGE_BLUR, EDGE_HI, EDGE_MIN = 1.7, 0.925, 95
RIB_BLUR, RIB_HI, RIB_MIN = 1.2, 0.955, 80
LENS_W = 3200   # the lens photo is kept up to this wide
FOLLOW = 0.5
LOCAL, ADAPT = 22, 0.3

def blur(a, sigma):
    r = math.ceil(sigma * 3)
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma * sigma))
    k /= k.sum()
    h, w = a.shape
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    a = sum(wt * p[:, i:i + w] for i, wt in enumerate(k))
    p = np.pad(a, ((r, r), (0, 0)), mode="edge")
    return sum(wt * p[i:i + h, :] for i, wt in enumerate(k))


def length(pts):
    return sum(math.dist(pts[i - 1], pts[i]) for i in range(1, len(pts)))


def simplify(pts, eps):
    """Ramer-Douglas-Peucker."""
    if len(pts) < 3:
        return pts
    (ax, ay), (bx, by) = pts[0], pts[-1]
    span = math.hypot(bx - ax, by - ay) or 1
    dmax, idx = 0, 0
    for i in range(1, len(pts) - 1):
        d = abs((by - ay) * pts[i][0] - (bx - ax) * pts[i][1] + bx * ay - by * ax) / span
        if d > dmax:
            dmax, idx = d, i
    if dmax <= eps:
        return [pts[0], pts[-1]]
    return simplify(pts[:idx + 1], eps)[:-1] + simplify(pts[idx:], eps)


def smooth(pts, closed, rounds):
    """Chaikin corner cutting."""
    for _ in range(rounds):
        out = [] if closed else [pts[0]]
        n = len(pts) if closed else len(pts) - 1
        for i in range(n):
            (ax, ay), (bx, by) = pts[i], pts[(i + 1) % len(pts)]
            out += [(ax * .75 + bx * .25, ay * .75 + by * .25), (ax * .25 + bx * .75, ay * .25 + by * .75)]
        pts = out if closed else out + [pts[-1]]
    return pts


# --------------------------------------------------------------------------- tone borders

# Marching squares. Corners a b c d (top-left, clockwise) set bits 1 2 4 8; sides are 0 top, 1 right, 2 bottom, 3 left.
CASES = [[], [(3, 0)], [(0, 1)], [(3, 1)], [(1, 2)], [(3, 0), (1, 2)], [(0, 2)], [(3, 2)],
         [(2, 3)], [(0, 2)], [(0, 1), (2, 3)], [(1, 2)], [(1, 3)], [(0, 1)], [(3, 0)], []]
SIDE = {0: ((0, 0), (1, 0)), 1: ((1, 0), (1, 1)), 2: ((0, 1), (1, 1)), 3: ((0, 0), (0, 1))}


def tone_border(V, t):
    h, w = V.shape
    up = V >= t
    code = up[:-1, :-1] * 1 + up[:-1, 1:] * 2 + up[1:, 1:] * 4 + up[1:, :-1] * 8
    point, links, segs = {}, {}, []

    def edge(x, y, side):
        (x0, y0), (x1, y1) = SIDE[side]
        key = (x + x0, y + y0, x + x1, y + y1)
        if key not in point:
            va, vb = V[key[1], key[0]], V[key[3], key[2]]
            f = (t - va) / (vb - va)
            point[key] = (key[0] + (key[2] - key[0]) * f, key[1] + (key[3] - key[1]) * f)
        return key

    for y, x in zip(*np.nonzero((code > 0) & (code < 15))):
        for s0, s1 in CASES[code[y, x]]:
            e0, e1 = edge(x, y, s0), edge(x, y, s1)
            links.setdefault(e0, []).append(len(segs))
            links.setdefault(e1, []).append(len(segs))
            segs.append((e0, e1))
    return join(segs, links, point)


def join(segs, links, point):
    used, lines = [False] * len(segs), []
    for i, (a, b) in enumerate(segs):
        if used[i]:
            continue
        used[i] = True
        chain = deque([a, b])
        for grow_end in (True, False):
            while True:
                end = chain[-1] if grow_end else chain[0]
                nxt = next((j for j in links[end] if not used[j]), None)
                if nxt is None:
                    break
                used[nxt] = True
                s0, s1 = segs[nxt]
                other = s1 if s0 == end else s0
                chain.append(other) if grow_end else chain.appendleft(other)
        lines.append([point[k] for k in chain])
    return lines


# ---------------------------------------------------------------------- edges and ribs

def follow(thin, strength, pct, min_px):
    """Keep crest pixels that reach the threshold somewhere, then walk them into single lines."""
    h, w = thin.shape
    hi = np.sort(strength, axis=None)[int(strength.size * pct)]
    keep = thin >= hi
    todo = list(zip(*np.nonzero(keep)))
    while todo:
        y, x = todo.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                v, u = y + dy, x + dx
                if 0 <= v < h and 0 <= u < w and not keep[v, u] and thin[v, u] >= hi * FOLLOW:
                    keep[v, u] = True
                    todo.append((v, u))

    def around(y, x):
        return [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                if (dy or dx) and 0 <= y + dy < h and 0 <= x + dx < w and keep[y + dy, x + dx]]

    pixels = list(zip(*np.nonzero(keep)))
    ends = [p for p in pixels if len(around(*p)) == 1]       # start from loose ends
    seen, lines = set(), []
    for start in ends + pixels:
        if start in seen:
            continue
        seen.add(start)
        chain, cur, step = [start], start, (0, 0)
        while True:
            options = [p for p in around(*cur) if p not in seen]
            if not options:
                break
            options.sort(key=lambda p: -((p[0] - cur[0]) * step[0] + (p[1] - cur[1]) * step[1]))
            nxt = options[0]
            seen.update(options)                              # side branches are absorbed, so lines stay single
            step = (nxt[0] - cur[0], nxt[1] - cur[1])
            chain.append(nxt)
            cur = nxt
        if len(chain) >= min_px:
            lines.append([(x + .5, y + .5) for y, x in chain])
    return lines


def judge_locally(a):
    return a / (ADAPT * blur(a, LOCAL) + (1 - ADAPT) * a.mean() + 1e-6)


def edges(L):
    V = blur(L, EDGE_BLUR)
    gx = np.zeros_like(V); gy = np.zeros_like(V)
    gx[1:-1, 1:-1] = (V[:-2, 2:] + 2 * V[1:-1, 2:] + V[2:, 2:]) - (V[:-2, :-2] + 2 * V[1:-1, :-2] + V[2:, :-2])
    gy[1:-1, 1:-1] = (V[2:, :-2] + 2 * V[2:, 1:-1] + V[2:, 2:]) - (V[:-2, :-2] + 2 * V[:-2, 1:-1] + V[:-2, 2:])
    mag = judge_locally(np.hypot(gx, gy))
    angle = np.degrees(np.arctan2(gy, gx)) % 180
    sector = np.digitize(angle, [22.5, 67.5, 112.5, 157.5]) % 4   # across the edge: 0°, 45°, 90°, 135°
    thin = np.zeros_like(mag)
    for s, (dx, dy) in enumerate([(1, 0), (1, 1), (0, 1), (-1, 1)]):
        a = np.roll(mag, (-dy, -dx), (0, 1)); b = np.roll(mag, (dy, dx), (0, 1))
        crest = (sector == s) & (mag >= a) & (mag >= b)
        thin[crest] = mag[crest]
    thin[[0, -1], :] = 0; thin[:, [0, -1]] = 0
    return follow(thin, mag, EDGE_HI, EDGE_MIN)


def ribs(L):
    G = blur(L, RIB_BLUR)
    xx = np.roll(G, -1, 1) - 2 * G + np.roll(G, 1, 1)
    yy = np.roll(G, -1, 0) - 2 * G + np.roll(G, 1, 0)
    xy = (np.roll(G, (-1, -1), (0, 1)) - np.roll(G, (-1, 1), (0, 1)) - np.roll(G, (1, -1), (0, 1)) + np.roll(G, (1, 1), (0, 1))) / 4
    curve = (xx + yy) / 2 + np.sqrt((xx - yy) ** 2 / 4 + xy ** 2)   # strongest bend: high across a dark streak
    nx, ny = xy, curve - xx
    n = np.hypot(nx, ny)
    nx = np.where(n > 1e-9, nx / np.maximum(n, 1e-9), 1.0); ny = np.where(n > 1e-9, ny / np.maximum(n, 1e-9), 0.0)
    resp = judge_locally(np.where(curve > 0, curve, 0))
    h, w = resp.shape
    Y, X = np.mgrid[0:h, 0:w]
    side = lambda sgn: resp[np.clip(np.floor(Y + sgn * ny + .5).astype(int), 0, h - 1), np.clip(np.floor(X + sgn * nx + .5).astype(int), 0, w - 1)]
    thin = np.where((resp > 0) & (resp >= side(1)) & (resp >= side(-1)), resp, 0)
    thin[:2, :] = 0; thin[-2:, :] = 0; thin[:, :2] = 0; thin[:, -2:] = 0
    return follow(thin, resp, RIB_HI, RIB_MIN)



def blank(img, boxes, k):
    """Paint each box (drawing units, scaled by k) with the median grey of its rim."""
    a = np.asarray(img).copy()
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = (round(v * k) for v in (x0, y0, x1, y1))
        rim = np.concatenate([a[y0, x0:x1], a[y1 - 1, x0:x1], a[y0:y1, x0], a[y0:y1, x1 - 1]])
        a[y0:y1, x0:x1] = np.median(rim, axis=0)
    return Image.fromarray(a)


def main(photo_path, mask_path, name, *boxes):
    out = Path(__file__).resolve().parent.parent / "assets" / "cars"
    photo = Image.open(photo_path).convert("RGB")
    mask = Image.open(mask_path).convert("L").resize(photo.size)
    box = mask.point(lambda v: 255 if v > 128 else 0).getbbox()
    pad = round(0.04 * (box[2] - box[0]))
    box = (max(0, box[0] - pad), max(0, box[1] - pad), min(photo.width, box[2] + pad), min(photo.height, box[3] + pad))
    photo, mask = photo.crop(box), mask.crop(box)
    scale = WORK_W / photo.width
    size = (WORK_W, round(photo.height * scale))
    boxes = [tuple(float(v) for v in b.split(",")) for b in boxes]
    if boxes:
        photo = blank(photo, boxes, 1 / scale)
    rgb = np.asarray(photo.resize(size, Image.LANCZOS), dtype=float) / 255
    M = np.asarray(mask.resize(size, Image.LANCZOS), dtype=float) / 255
    L = rgb @ [0.2126, 0.7152, 0.0722]
    h, w = L.shape

    inner = np.asarray(Image.fromarray((M > .5).astype(np.uint8) * 255).filter(ImageFilter.MinFilter(7))) > 0
    inside = lambda p: inner[min(h - 1, max(0, round(p[1]))), min(w - 1, max(0, round(p[0])))]

    def keep_inside(line):
        runs, cur = [], []
        for p in line:
            if inside(p): cur.append(p)
            elif cur: runs.append(cur); cur = []
        if cur: runs.append(cur)
        return runs

    paths = []
    for line in tone_border(blur(M, 1.5), 0.5):
        if length(line) > 200:
            closed = math.dist(line[0], line[-1]) < 1.5
            paths.append((smooth(simplify(line, .6), closed, 3), closed, 3))

    Lm = np.where(M > .5, L, blur(np.where(M > .5, L, L.mean()), 6))
    V = blur(Lm, TONE_BLUR)
    vals = V[M > .5]
    lo, hi = np.sort(vals)[[int(vals.size * .03), int(vals.size * .995)]]
    for i in range(1, TONES + 1):
        for line in tone_border(V, lo + (hi - lo) * i / (TONES + 1)):
            for run in keep_inside(line):
                if length(run) >= TONE_MIN:
                    paths.append((smooth(simplify(run, .7), False, 2), False, 1))

    for lines, min_len in ((edges(Lm), EDGE_MIN), (ribs(Lm), RIB_MIN)):
        for line in lines:
            for run in keep_inside(line):
                if length(run) >= min_len:
                    paths.append((smooth(simplify(run, .8), False, 2), False, 2))

    paths.sort(key=lambda p: (-p[2], -length(p[0])))
    els = []
    for pts, closed, kind in paths:
        x0, y0 = pts[0]
        step = " ".join(f"{bx - ax:.1f} {by - ay:.1f}" for (ax, ay), (bx, by) in zip(pts, pts[1:]))
        cls = ' class="s"' if kind == 3 else ""
        els.append(f'<path{cls} d="M{x0:.1f} {y0:.1f}l{step}{"z" if closed else ""}"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" fill="none" stroke="#fff" '
           f'stroke-linejoin="round" stroke-linecap="round">{"".join(els)}</svg>\n')
    (out / f"{name}.svg").write_text(svg)

    car = Image.composite(photo.convert("L"), Image.new("L", photo.size, 0), mask)
    if car.width > LENS_W:
        car = car.resize((LENS_W, round(car.height * LENS_W / car.width)), Image.LANCZOS)
    car.save(out / f"{name}.webp", quality=80)
    print(f"{name}: {len(paths)} lines, {w}x{h}, svg {len(svg) // 1024} KB")


if __name__ == "__main__":
    main(*sys.argv[1:])
