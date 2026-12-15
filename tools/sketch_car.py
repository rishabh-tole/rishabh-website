"""Detailed line drawing of a car: an XDoG sketch, vectorised, over hand-placed lines.

  python tools/sketch_car.py spec.json photo.png mask.png name [--hi photo4x.png] [--preview out.png]

--hi is the same crop at 4 px per unit (with photo4x-mask.png beside it); with it, a
Sato ridge filter adds thin dark lines (shut lines, lettering) as single centre lines.

photo.png and mask.png are the car at 2 pixels per drawing unit, cropped as trace_car.py
crops it (the drawing is 1400 units wide). spec.json is the same file draw_car.py takes:
its curves and outline are the structure, drawn a little heavier; its wheels give the
ellipses. On top of the structure goes the detail:

1. L0 smoothing flattens reflections without moving edges.
2. XDoG (extended difference of Gaussians) turns the photo into a pen sketch: one line
   per edge, all the small features kept.
3. The sketch is thinned to 1-pixel centre lines, linked into strokes, smoothed and
   simplified. Specks and strokes that only repeat a structure line are dropped.
4. Strokes inside a rim are moved into the wheel, in its unit circle, so the page can
   turn the real spokes; the tyre's texture is dropped and its edge drawn as a ring.
"""
import json, math, sys
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draw_car import catmull, snap, blur1, to_path, outline, rdp, PX   # noqa: E402
from trace_car import link                                              # noqa: E402

L0 = 0.006          # reflection flattening
SIGMA, K, P, PHI = 0.8, 1.6, 22, 60   # XDoG
MIN_LEN = 12        # drawing units; shorter strokes are specks
NEAR = 2.6          # a detail stroke this close to a structure line repeats it
TYRE = 1.25         # tyre ring, in rim radii
RIDGE = 0.03        # Sato ridge threshold (4x photo, after CLAHE)
CLAHE = 2.0         # local contrast equalisation before the ridge filter
RIDGE_LEN = 5       # ridges are cleaner, so shorter ones are kept
CROWD_R, CROWD_N, CROWD_LEN = 14, 7, 30   # texture: radius, neighbours, keep-length
FINE_LEN = 1.5      # inside "fine" boxes (lettering) almost everything is kept


def xdog(gray):
    a = cv2.GaussianBlur(gray, (0, 0), SIGMA)
    b = cv2.GaussianBlur(gray, (0, 0), SIGMA * K)
    s = (1 + P) * a - P * b
    return np.where(s > 0, 1, 1 + np.tanh(PHI * s))


def join(strokes, gap=8.0, max_turn=32):
    """Bridge small gaps: join stroke ends that are close and point at each other."""
    def end(p, at_start):
        q = p if not at_start else p[::-1]
        k = min(len(q) - 1, 6)
        d = q[-1] - q[-1 - k]
        return q[-1], d / (np.linalg.norm(d) + 1e-9)
    ends = []
    for i, p in enumerate(strokes):
        for a in (0, 1):
            pt, d = end(p, a == 0)
            ends.append((i, a, pt, d))
    P = np.array([e[2] for e in ends])
    cands = []
    for x, (i, a, pt, d) in enumerate(ends):
        dist = np.linalg.norm(P - pt, axis=1)
        for y in np.nonzero(dist < gap)[0]:
            j, b, pt2, d2 = ends[y]
            if j <= i:
                continue
            v = pt2 - pt
            n = np.linalg.norm(v)
            # both ends should face each other: d along v, d2 against v
            if n > 0.3:
                v = v / n
                if d @ v < math.cos(math.radians(max_turn)) or -(d2 @ v) < math.cos(math.radians(max_turn)):
                    continue
            elif d @ -d2 < math.cos(math.radians(max_turn)):
                continue
            cands.append((dist[y], x, y))
    cands.sort()
    link_to, used = {}, set()
    for _, x, y in cands:
        if x in used or y in used:
            continue
        used.update((x, y))
        link_to[x], link_to[y] = y, x
    # walk chains
    seen, out = set(), []
    def other(x):   # the other end of the same stroke
        return x ^ 1
    for start in range(len(ends)):
        i = start // 2
        if i in seen or start in link_to and other(start) not in link_to and False:
            continue
        if i in seen:
            continue
        # find a chain end to start from
        x = start
        steps = 0
        while x in link_to and steps < len(ends):
            y = link_to[x]
            x = other(y)
            if x // 2 == i:
                break
            steps += 1
        chain, x = [], x
        while True:
            k = x // 2
            if k in seen:
                break
            seen.add(k)
            p = strokes[k]
            # x is the end we enter from: walk the stroke away from it
            chain.append(p if x % 2 == 0 else p[::-1])
            y = other(x)
            if y not in link_to:
                break
            x = link_to[y]
        out.append(np.vstack(chain))
    return out


def wheel_uv(e, x, y):
    cx, cy, rx, ry, deg = e
    a = math.radians(deg)
    dx, dy = x - cx, y - cy
    return (dx * math.cos(a) + dy * math.sin(a)) / rx, (-dx * math.sin(a) + dy * math.cos(a)) / ry


def main(spec_path, photo_path, mask_path, name, *rest):
    spec = json.load(open(spec_path))
    preview = rest[rest.index("--preview") + 1] if "--preview" in rest else None
    hi = rest[rest.index("--hi") + 1] if "--hi" in rest else None
    photo = cv2.imread(photo_path)
    mask = cv2.imread(mask_path, 0)
    h, w = mask.shape
    W, H = w / PX, h / PX
    gray = cv2.GaussianBlur(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    wheels = [wh["e"] for wh in spec.get("wheels", [])]

    # Structure: the hand-placed curves and the outline.
    structure = []
    for pts, closed in outline(mask, spec["outline"].get("cut", []), spec["outline"].get("drop", [])):
        structure.append((pts, closed, "s"))
    for c in spec["curves"]:
        closed = c.get("closed", False)
        pts = blur1(snap(catmull(c["p"], closed), closed, c.get("snap", 3), mag), c.get("smooth", 2.5), closed)
        structure.append((pts, closed, "s"))

    # Where the structure is, so detail does not draw the same line twice.
    near = np.zeros((h, w), np.uint8)
    for pts, closed, _ in structure:
        cv2.polylines(near, [np.round(pts * PX).astype(np.int32)], closed, 255, max(1, round(NEAR * PX * 2)))

    # Detail: the XDoG sketch, thinned and linked into strokes.
    flat = cv2.ximgproc.l0Smooth(photo, None, L0, 2.0)
    sk = xdog(cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
    ink = (sk < 0.5) & (cv2.erode((mask > 128).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    thin = skeletonize(ink).astype(np.uint8)
    # Inside the rims, the flow-based filter draws straighter spokes than XDoG.
    if wheels:
        from fdog import fdog
        rim = np.zeros((h, w), np.uint8)
        for cx, cy, rx, ry, deg in wheels:
            cv2.ellipse(rim, (round(cx * PX), round(cy * PX)), (round(rx * PX * 0.99), round(ry * PX * 0.99)), deg, 0, 360, 1, -1)
        fl = fdog(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255)
        thin[rim > 0] = skeletonize((fl < 0.5) & (rim > 0))[rim > 0]
    raw = [blur1(np.array(s, float) / PX, 2.0, False) for s in link(thin) if len(s) >= 4]
    edges = [blur1(p, 1.5, False) for p in join(raw)]

    # Ridges: thin dark lines (shut lines, lettering, slats) found at 4x as single centre
    # lines. Edge strokes that sit on a ridge are dropped so nothing is drawn twice.
    ridges = []
    if hi:
        from skimage.filters import sato
        from skimage.morphology import remove_small_holes, remove_small_objects
        hp, hm = cv2.imread(hi), cv2.imread(hi.replace(".png", "-mask.png"), 0)
        S = hp.shape[1] / W
        # Even out the light first, so the shaded rear gets as much line as the lit front;
        # the rims and lettering keep the plain photo, where equalising only adds noise.
        g0 = cv2.cvtColor(hp, cv2.COLOR_BGR2GRAY)
        g8 = cv2.createCLAHE(clipLimit=CLAHE, tileGridSize=(8, 8)).apply(g0)
        r = sato(g8.astype(np.float32) / 255, sigmas=(1.5, 2.5), black_ridges=True)
        plain = np.zeros(g0.shape, np.uint8)
        for cx, cy, rx, ry, deg in wheels:
            cv2.ellipse(plain, (round(cx * S), round(cy * S)), (round(rx * S * 1.02), round(ry * S * 1.02)), deg, 0, 360, 1, -1)
        for x0, y0, x1, y1 in spec.get("fine", []):
            plain[round(y0 * S):round(y1 * S), round(x0 * S):round(x1 * S)] = 1
        if plain.any():
            r0 = sato(g0.astype(np.float32) / 255, sigmas=(1.5, 2.5), black_ridges=True)
            r = np.where(plain > 0, r0 * RIDGE / 0.025, r)
        m = (r > spec.get("ridge", RIDGE)) & (cv2.erode((hm > 128).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        m = remove_small_holes(m, max_size=60)
        m = remove_small_objects(m, max_size=40)
        rr = [blur1(np.array(q, float) / S, 1.2, False) for q in link(skeletonize(m).astype(np.uint8)) if len(q) >= 4]
        ridges = [blur1(p, 1.0, False) for p in join(rr, gap=4.0, max_turn=35)]
        on_ridge = np.zeros((h, w), np.uint8)
        for p in ridges:
            if len(p) > 1:
                cv2.polylines(on_ridge, [np.round(p * PX).astype(np.int32)], False, 255, max(1, round(1.6 * PX * 2)))
        def mostly_on(p):
            xi = np.clip(np.round(p[:, 0] * PX).astype(int), 0, w - 1)
            yi = np.clip(np.round(p[:, 1] * PX).astype(int), 0, h - 1)
            return np.mean(on_ridge[yi, xi] > 0) > 0.6
        edges = [p for p in edges if not mostly_on(p)]

    detail, wheel_lines = [], [[] for _ in wheels]
    for p, min_len in [(p, MIN_LEN) for p in edges] + [(p, RIDGE_LEN) for p in ridges]:
        L = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
        mid = p[len(p) // 2]
        fine = any(x0 <= mid[0] <= x1 and y0 <= mid[1] <= y1 for x0, y0, x1, y1 in spec.get("fine", []))
        if L < (FINE_LEN if fine else min_len):
            continue
        # specks in the paint come out as tiny loops: keep strokes that actually go somewhere
        if not fine and np.hypot(*np.ptp(p, axis=0)) < 7:
            continue
        # quiet boxes: busy areas (reflections, lamp internals) keep only long strokes
        if any(x0 <= mid[0] <= x1 and y0 <= mid[1] <= y1 and L < m for x0, y0, x1, y1, m in spec.get("quiet", [])):
            continue
        # which wheel, if any, and where in it
        uv = None
        for i, e in enumerate(wheels):
            u, v = wheel_uv(e, p[:, 0], p[:, 1])
            r = np.hypot(u, v)
            if np.mean(r < TYRE + 0.04) > 0.5:
                uv = (i, np.stack([u, v], 1), r)
                break
        if uv:
            i, q, r = uv
            if np.mean(r < 0.97) > 0.6:            # the rim and spokes: they turn
                q = rdp(q, 0.006)
                wheel_lines[i].append({"p": [[round(a, 4), round(b, 4)] for a, b in q], "closed": False, "cls": "d"})
            continue                                # tyre texture: dropped
        xi = np.clip(np.round(p[:, 0] * PX).astype(int), 0, w - 1)
        yi = np.clip(np.round(p[:, 1] * PX).astype(int), 0, h - 1)
        if np.mean(near[yi, xi] > 0) > 0.7:
            continue
        detail.append((p, False, "d"))

    # Texture (carbon weave, grille mesh, speckled reflections) comes out as a thick crowd
    # of short strokes. Keep the long ones there; drop short ones whose neighbourhood is crowded.
    if detail:
        from scipy.spatial import cKDTree
        mids = np.array([p[len(p) // 2] for p, _, _ in detail])
        lens = np.array([float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))) for p, _, _ in detail])
        crowd = np.array([len(n) - 1 for n in cKDTree(mids).query_ball_point(mids, CROWD_R)])
        fine_box = lambda m: any(x0 <= m[0] <= x1 and y0 <= m[1] <= y1 for x0, y0, x1, y1 in spec.get("fine", []))
        detail = [d for d, L, c, m in zip(detail, lens, crowd, mids) if L >= CROWD_LEN or c < CROWD_N or fine_box(m)]

    # Wheels: tyre and rim rings stay put, the traced detail inside turns.
    ring = lambda r: [[round(r * math.cos(t), 4), round(r * math.sin(t), 4)] for t in np.linspace(0, 2 * math.pi, 73)[:-1]]
    art = []
    for e, lines in zip(wheels, wheel_lines):
        art.append({"e": e, "lines": [{"p": ring(TYRE), "closed": True, "cls": "s", "still": 1},
                                      {"p": ring(1.0), "closed": True, "cls": "", "still": 1}] + lines})

    # Order for the draw-on: structure first, then detail, longest first.
    detail.sort(key=lambda d: -len(d[0]))
    paths = [(to_path(p, c), k) for p, c, k in structure + detail]
    root = Path(__file__).resolve().parent.parent / "assets" / "cars"
    body = "\n".join(f'<path d="{d}" class="{k}"/>' for d, k in paths if d)
    (root / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W:.0f} {H:.0f}" fill="none" '
        f'stroke-linecap="round" stroke-linejoin="round">\n{body}\n</svg>\n')
    (root / f"{name}.wheels.json").write_text(json.dumps(art, separators=(",", ":")))
    print(f"{name}: {len(structure)} structure, {len(detail)} detail, {[len(l) for l in wheel_lines]} wheel strokes")

    if preview:
        z = 1.5
        img = np.zeros((round(H * z), round(W * z), 3), np.uint8)
        for p, c, k in structure + detail:
            cv2.polylines(img, [np.round(p * z).astype(np.int32)], c, (255, 255, 255) if k == "s" else (200, 200, 200), 1, cv2.LINE_AA)
        for e, a in zip(wheels, art):
            cx, cy, rx, ry, deg = e
            an = math.radians(deg)
            for l in a["lines"]:
                q = np.array(l["p"])
                P2 = np.stack([cx + rx * q[:, 0] * math.cos(an) - ry * q[:, 1] * math.sin(an),
                               cy + rx * q[:, 0] * math.sin(an) + ry * q[:, 1] * math.cos(an)], 1)
                cv2.polylines(img, [np.round(P2 * z).astype(np.int32)], l["closed"], (200, 200, 200), 1, cv2.LINE_AA)
        cv2.imwrite(preview, img)


if __name__ == "__main__":
    main(*sys.argv[1:])
