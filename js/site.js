{
  const root = document.documentElement;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (still) root.classList.add("still");

  const NS = "http://www.w3.org/2000/svg";
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const ease = (t) => t * t * (3 - 2 * t);
  const easeOut = (t) => 1 - (1 - t) ** 3;
  const lerp = (a, b, t) => a + (b - a) * t;
  const small = () => innerWidth <= 760;
  let uid = 0;

  /* ---------- Cars: inline the traced SVG so each line can draw itself ---------- */
  async function loadCar(el) {
    const base = el.dataset.src;
    const text = await fetch(base + ".svg").then((r) => r.text());
    el.insertAdjacentHTML("afterbegin", text);
    const svg = el.querySelector("svg");
    const vb = svg.viewBox.baseVal;
    el.svg = svg;
    el.vbW = vb.width;
    el.vbH = vb.height;
    el.style.aspectRatio = `${vb.width} / ${vb.height}`;
    el.photo = el.querySelector(".photo");
    if (el.photo) el.photo.src = base + ".webp";
    el.paths = [...svg.querySelectorAll("path")];
    for (const p of el.paths) {
      p.setAttribute("pathLength", "1");
      p.style.strokeDasharray = "1 1";
    }
    if (el.dataset.art) el.art = await fetch(el.dataset.art).then((r) => r.json());
    wheels(el);
    el.drawn = -1;
    draw(el, still ? 1 : 0);
    if (el.dataset.dims) dims(el);
    el.classList.add("ready");
    return el;
  }

  // Wheels are drawn, not traced: tyre, rim, spokes and hub, laid out on a unit circle
  // and mapped onto each wheel's ellipse (a circle seen at an angle). The spokes and hub
  // are rebuilt at the wheel's angle every frame, so the whole wheel rolls cleanly.
  // Lines are kept in drawing units (no scaled groups) so they draw on like the rest.
  function rim(spec) {
    const [n0, kind = "single", a = ".08", b = ".06"] = spec.split(" ");
    const rings = [1.26, 1], turning = [], hub = [0.9, 0.2, 0.09];
    const P = (r, t) => [r, t];
    if (n0 === "hubcap") {
      // A 356 steel wheel: slots near the rim and a domed hubcap.
      hub.length = 0;
      hub.push(0.9, 0.58, 0.5, 0.16);
      for (let k = 0; k < 10; k++) {
        const t = (k / 10) * Math.PI * 2;
        turning.push([P(0.66, t - 0.06), P(0.8, t - 0.05)], [P(0.66, t + 0.06), P(0.8, t + 0.05)]);
      }
      return { rings, hub, turning };
    }
    const n = +n0, wh = +a, wr = +b, r0 = 0.21, r1 = 0.88;
    for (let k = 0; k < n; k++) {
      const t = (k / n) * Math.PI * 2;
      if (kind === "y") {
        // Each spoke forks halfway out into two arms.
        const d = (Math.PI / n) * 0.42, rm = 0.52;
        turning.push([P(r0, t - wh / r0), P(rm, t - wh / rm), P(r1, t - d - wr / r1)]);
        turning.push([P(r0, t + wh / r0), P(rm, t + wh / rm), P(r1, t + d + wr / r1)]);
        turning.push([P(r1, t - d + wr / r1), P(rm + 0.1, t), P(r1, t + d - wr / r1)]);
      } else {
        turning.push([P(r0, t - wh / r0), P(r1, t - wr / r1)], [P(r0, t + wh / r0), P(r1, t + wr / r1)]);
      }
    }
    return { rings, hub, turning };
  }
  function wheels(el) {
    const list = JSON.parse(el.dataset.wheels || "[]");
    el.wheels = [];
    el.angle = 0;
    el.spin = +(el.dataset.dir || 1);
    const g = document.createElementNS(NS, "g");
    el.svg.appendChild(g);
    const add = (d, cls) => {
      const p = document.createElementNS(NS, "path");
      p.setAttribute("d", d);
      if (cls) p.setAttribute("class", cls);
      p.setAttribute("pathLength", "1");
      p.style.strokeDasharray = "1 1";
      g.appendChild(p);
      el.paths.push(p);
      return p;
    };
    if (el.art) return drawnWheels(el, add);
    const shape = rim(el.dataset.rim || "5 single .08 .06");
    for (const [cx, cy, rx, ry, deg] of list) {
      const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
      const map = (r, t) => {
        const u = r * Math.cos(t) * rx, v = r * Math.sin(t) * ry;
        return `${(cx + u * c - v * s).toFixed(1)} ${(cy + u * s + v * c).toFixed(1)}`;
      };
      const ring = (r) => `M${map(r, 0)}A${r * rx} ${r * ry} ${deg} 1 1 ${map(r, Math.PI)}A${r * rx} ${r * ry} ${deg} 1 1 ${map(r, 0)}`;
      shape.rings.forEach((r, i) => add(ring(r), i === 0 ? "s" : ""));
      shape.hub.forEach((r) => add(ring(r)));
      const lines = shape.turning.map(() => add(""));
      const w = { lines, shape, map, last: null };
      w.set = (th) => {
        th = Math.round(th * 400) / 400;
        if (th === w.last) return;
        w.last = th;
        shape.turning.forEach((pts, i) => lines[i].setAttribute("d", "M" + pts.map(([r, t]) => map(r, t + th)).join("L")));
      };
      w.set(0);
      el.wheels.push(w);
    }
  }

  // Wheels traced from the photo (tools/draw_car.py): lines in each wheel's unit circle.
  // Rings stay put; everything else is turned about the axle and mapped back each frame.
  function drawnWheels(el, add) {
    for (const { e: [cx, cy, rx, ry, deg], lines } of el.art) {
      const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
      const map = (u, v) => `${(cx + u * rx * c - v * ry * s).toFixed(1)} ${(cy + u * rx * s + v * ry * c).toFixed(1)}`;
      const d = (pts, closed, co = 1, si = 0) =>
        "M" + pts.map(([u, v]) => map(u * co - v * si, u * si + v * co)).join("L") + (closed ? "Z" : "");
      const moving = [];
      for (const l of lines) {
        const p = add(d(l.p, l.closed), l.cls);
        if (!l.still) moving.push([p, l]);
      }
      const w = { last: null };
      w.set = (th) => {
        th = Math.round(th * 400) / 400;
        if (th === w.last) return;
        w.last = th;
        const co = Math.cos(th), si = Math.sin(th);
        for (const [p, l] of moving) p.setAttribute("d", d(l.p, l.closed, co, si));
      };
      el.wheels.push(w);
    }
  }

  // Roll every wheel to angle t (radians) about its axle.
  function turn(el, t) {
    if (!el.wheels) return;
    for (const w of el.wheels) w.set(t % (Math.PI * 2));
  }

  // Engineering-drawing marks for the about sheet: centre lines on the wheels, and
  // dimension lines for length, wheelbase and height, in the car's drawing units.
  function dims(el) {
    const d = JSON.parse(el.dataset.dims);
    const g = document.createElementNS(NS, "g");
    g.setAttribute("class", "dims");
    const lines = [], add = (dd, cls) => {
      const p = document.createElementNS(NS, "path");
      p.setAttribute("d", dd);
      if (cls) p.setAttribute("class", cls);
      p.setAttribute("pathLength", "1");
      p.style.strokeDasharray = cls ? "" : "1 1";
      g.appendChild(p);
      lines.push(p);
    };
    const tick = (x, y, dir) => `M${x} ${y}l${8 * dir} -6M${x} ${y}l${8 * dir} 6`;
    const label = (x, y, t, rot) => {
      const e = document.createElementNS(NS, "text");
      e.setAttribute("x", x); e.setAttribute("y", y);
      e.setAttribute("text-anchor", "middle");
      if (rot) e.setAttribute("transform", `rotate(-90 ${x} ${y})`);
      e.textContent = t;
      g.appendChild(e);
      return e;
    };
    const yw = d.y1 + 48, yl = d.y1 + 104, xh = d.x1 + 64;
    for (const [cx, cy, rx, ry] of JSON.parse(el.dataset.wheels)) {
      add(`M${cx - rx * 1.25} ${cy}H${cx + rx * 1.25}M${cx} ${cy - ry * 1.18}V${cy + ry * 1.18}`, "cl");
    }
    add(`M${d.w0} ${d.y1 - 20}V${yw + 14}M${d.w1} ${d.y1 + 8}V${yw + 14}M${d.w0} ${yw}H${d.w1}` + tick(d.w0, yw, 1) + tick(d.w1, yw, -1));
    add(`M${d.x0} ${d.y1 - 120}V${yl + 14}M${d.x1} ${d.y1 - 160}V${yl + 14}M${d.x0} ${yl}H${d.x1}` + tick(d.x0, yl, 1) + tick(d.x1, yl, -1));
    add(`M${d.x1 + 20} ${d.y0}H${xh + 14}M${d.x1 + 20} ${d.y1}H${xh + 14}M${xh} ${d.y0}V${d.y1}`
      + `M${xh} ${d.y0}l-6 8M${xh} ${d.y0}l6 8M${xh} ${d.y1}l-6 -8M${xh} ${d.y1}l6 -8`);
    const texts = [label((d.w0 + d.w1) / 2, yw - 12, d.wb), label((d.x0 + d.x1) / 2, yl - 12, d.len), label(xh - 14, (d.y0 + d.y1) / 2, d.h, true)];
    el.svg.appendChild(g);
    el.dimG = g;
    el.dimLines = lines;
    el.dimTexts = texts;
  }

  // Lines draw in their stored order (outline first, then longest), overlapping.
  function draw(el, p) {
    p = clamp(p);
    if (!el.paths || Math.abs(p - el.drawn) < 1e-4) return;
    el.drawn = p;
    const n = el.paths.length;
    for (let i = 0; i < n; i++) {
      const v = String(1 - easeOut(clamp((p - (i / n) * 0.62) / 0.38)));
      el.paths[i].style.strokeDashoffset = v;
    }
  }

  // Place a car: width W, centred on (cx, cy) in viewport pixels.
  function place(el, W, cx, cy) {
    const H = W * (el.vbH / el.vbW);
    el.style.width = W + "px";
    el.style.left = cx - W / 2 + "px";
    el.style.top = cy - H / 2 + "px";
    el.base = { L: cx - W / 2, T: cy - H / 2, W, H };
  }

  // A turn: the drawing squashes sideways (sx < 1) and drifts left (dx, in pixels), as if
  // the car were rotating on the spot. Paired with drawing out and in, one car turns into
  // the next. Fully open (sx 1, dx 0) clears the transform.
  function yaw(el, sx, dx = 0) {
    el.style.transform = sx >= 0.999 && Math.abs(dx) < 0.5 ? "" : `translate3d(${dx.toFixed(1)}px, 0, 0) scaleX(${sx.toFixed(4)})`;
  }

  // The lens: the photo inside a circle at (x, y) in the car's own drawing units.
  function lens(el, x, y, r) {
    el.style.setProperty("--lx", (x / el.vbW) * 100 + "%");
    el.style.setProperty("--ly", (y / el.vbH) * 100 + "%");
    el.style.setProperty("--r", Math.max(0, r) + "px");
  }

  // Zoom by moving the SVG's viewBox, so lines are redrawn sharp at every scale;
  // the photo underneath is a bitmap and moves with it.
  function camera(el, c) {
    const k = el.vbW / el.base.W;
    el.svg.setAttribute("viewBox", `${(-c.tx * k) / c.s} ${(-c.ty * k) / c.s} ${el.vbW / c.s} ${el.vbH / c.s}`);
    el.photo.style.transform = `translate3d(${c.tx}px, ${c.ty}px, 0) scale(${c.s})`;
  }

  /* ---------- Smooth scroll ---------- */
  let lenis = null;
  gsap.registerPlugin(ScrollTrigger);
  if (!still) {
    lenis = new Lenis({ lerp: 0.085, anchors: true });
    lenis.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((t) => lenis.raf(t * 1000));
    gsap.ticker.lagSmoothing(0);
  }

  /* ---------- Scenes: one per project ---------- */
  const scenes = [...document.querySelectorAll(".work")].map((sec) => {
    const sc = {
      sec,
      pin: sec.querySelector(".pin"),
      car: sec.querySelector(".car:not(.alt)"),
      head: sec.querySelector(".head"),
      steps: [...sec.querySelectorAll(".steps li")],
      leader: sec.querySelector(".leader"),
      rail: sec.querySelector(".rail"),
      active: -1,
      pre: +(sec.dataset.pre || 0),
    };
    sc.N = sc.steps.length;
    sc.path = sc.leader.querySelector("path");
    sc.dot = sc.leader.querySelector(".dot");
    sc.ring = sc.leader.querySelector(".ring");
    sc.path.setAttribute("pathLength", "1");
    sc.path.style.strokeDasharray = "1 1";
    sec.style.setProperty("--parts", sc.N);
    sec.style.setProperty("--pre", sc.pre);
    sc.ticks = sc.steps.map((li, i) => {
      const b = document.createElement("button");
      b.type = "button";
      const part = li.querySelector(".part").textContent;
      b.innerHTML = `<span>${String(i + 1).padStart(2, "0")} ${part}</span><i></i>`;
      b.setAttribute("aria-label", part);
      b.addEventListener("click", () => {
        if (!sc.st) return;
        const y = sc.st.start + ((i + 1.62 + sc.pre) / (sc.N + 2 + sc.pre)) * (sc.st.end - sc.st.start);
        lenis ? lenis.scrollTo(y, { duration: 1.6 }) : scrollTo(0, y);
      });
      sc.rail.appendChild(b);
      return b;
    });
    return sc;
  });

  const heroCar = document.getElementById("hero-car");
  const sideCar = document.getElementById("hero-side");
  const first = scenes.find((sc) => sc.pre);
  const pin0 = first.pin;
  const frameRect = pin0.querySelector(".frame rect");
  const nameEl = pin0.querySelector(".name");
  const hint = pin0.querySelector(".hint");
  const hello = pin0.querySelector(".hello");
  const tag = pin0.querySelector(".notes .tag");
  const notesList = pin0.querySelector(".notes ol");
  const notes = [...pin0.querySelectorAll(".notes li")];
  const block = pin0.querySelector(".block");

  /* ---------- Layout ---------- */
  // A camera that shows car el at width W centred on (cx, cy), relative to where it is placed.
  function shot(el, W, cx, cy) {
    const b = el.base, s = W / b.W, H = W * (el.vbH / el.vbW);
    return { tx: cx - W / 2 - b.L, ty: cy - H / 2 - b.T, s };
  }
  function layout() {
    const vw = innerWidth, vh = innerHeight;
    const inset = small() ? 12 : 22;
    frameRect.setAttribute("x", inset); frameRect.setAttribute("y", inset);
    frameRect.setAttribute("width", Math.max(0, vw - inset * 2)); frameRect.setAttribute("height", Math.max(0, vh - inset * 2));
    frameRect.setAttribute("pathLength", "1");
    frameRect.style.strokeDasharray = "1 1";
    if (still) return;
    for (const sc of scenes) {
      const car = sc.car;
      if (!car.vbW) continue;
      const wide = car.vbW / car.vbH > 2.4;
      const W = small() ? vw * 0.98 : Math.min(wide ? 1240 : 1120, vw * (wide ? 0.66 : 0.6));
      place(car, W, small() ? vw / 2 : vw * 0.6, small() ? vh * 0.46 : vh * 0.52);
      // Each part's camera: scale, and the shift that lands the part on the focus point.
      const fx = small() ? vw * 0.5 : vw * 0.63, fy = small() ? vh * 0.44 : vh * 0.47;
      car.cams = [{ tx: 0, ty: 0, s: 1 }].concat(sc.steps.map((li) => {
        const s = +li.dataset.s;
        const u = (+li.dataset.x / car.vbW) * car.base.W, v = (+li.dataset.y / car.vbH) * car.base.H;
        return { tx: fx - car.base.L - s * u, ty: fy - car.base.T - s * v, s, x: +li.dataset.x, y: +li.dataset.y };
      }));
    }
    // The first car's two extra shots: big under the name, then on the drawing sheet.
    if (heroCar.base) {
      heroCar.heroCam = small() ? shot(heroCar, vw * 0.96, vw / 2, vh * 0.58) : shot(heroCar, Math.min(1180, vw * 0.84), vw / 2, vh * 0.6);
      heroCar.aboutCam = small() ? shot(heroCar, vw * 0.9, vw * 0.48, vh * 0.43) : shot(heroCar, Math.min(1080, vw * 0.52), vw * 0.7, vh * 0.36);
    }
  }

  /* ---------- Hero ---------- */
  const name = pin0.querySelectorAll(".name span");
  const intro = { p: 0 };
  function heroIntro() {
    if (still) return;
    gsap.fromTo(name, { yPercent: 40, opacity: 0 }, { yPercent: 0, opacity: 1, duration: 1.6, stagger: 0.1, ease: "expo.out" });
    gsap.fromTo(".lede, .cue", { opacity: 0 }, { opacity: 1, duration: 1.4, delay: 1.4, ease: "power2.out" });
    gsap.to(intro, { p: 1, duration: 3.2, delay: 0.25, ease: "power2.inOut" });
  }

  /* ---------- Intro: one car, two fades ----------
     The car never leaves. The black fades through grey to paper while the white lines
     fade through grey to ink, and the sheet draws itself in around the car. Leaving runs
     the same fade back, and the car lands where the first project picks it up. */
  const seg = (p, a, b) => clamp((p - a) / (b - a));
  const WHITE = [242, 242, 240], BLACK = [0, 0, 0], INK = [22, 22, 22], PAPER = [246, 246, 243];
  const mix = (a, b, t) => `rgb(${a.map((v, i) => Math.round(lerp(v, b[i], t)))})`;
  function introAt(q, c0) {
    const car = heroCar;
    // Camera: under the name, then onto the sheet, then to the first project's framing.
    let c;
    if (q < 0.5) c = between(car.heroCam, car.aboutCam, ease(seg(q, 0.06, 0.3)));
    else c = between(car.aboutCam, c0, ease(seg(q, 0.72, 0.96)));
    camera(car, c);

    // The turn. The page opens on the car side-on; as it moves onto the sheet it turns
    // left to show its front, then turns once more on its way to the first project.
    const W = car.base.W * c.s, H = car.base.H * c.s;
    const out = ease(seg(q, 0.04, 0.15)), inn = ease(seg(q, 0.11, 0.28));
    const spin = Math.sin(Math.PI * seg(q, 0.74, 0.95));
    let sx = 0.1 + 0.9 * inn, dx = (1 - inn) * W * 0.09;
    sx *= 1 - 0.88 * spin;
    yaw(car, sx, dx - spin * W * 0.05);
    draw(car, Math.min(inn, 1 - 0.8 * spin));
    if (sideCar && sideCar.vbW) {
      // The side view rides the same camera: same width, wheels on the same ground.
      const sw = W * 1.02, sh = sw * (sideCar.vbH / sideCar.vbW);
      const L = car.base.L + c.tx, T = car.base.T + c.ty;
      place(sideCar, sw, L + W / 2, T + H - sh / 2);
      yaw(sideCar, 1 - 0.9 * out, -out * W * 0.09);
      draw(sideCar, intro.p * (1 - out));
      sideCar.style.visibility = out >= 1 ? "hidden" : "";
    }

    // The name lifts away.
    const n = ease(seg(q, 0.01, 0.1));
    nameEl.style.transform = `translate3d(0, ${-n * 70}px, 0)`;
    nameEl.style.opacity = 1 - n;
    nameEl.style.visibility = n >= 1 ? "hidden" : "";
    hint.style.opacity = 1 - seg(q, 0, 0.05);

    // How far the background is from black to paper. The lines stay light while it is
    // dark, turn to ink quickly as it passes mid-grey, then stay dark on the paper.
    const t = q < 0.5 ? ease(seg(q, 0.05, 0.28)) : 1 - ease(seg(q, 0.7, 0.93));
    const lt = ease(seg(t, 0.4, 0.62));
    const line = mix(WHITE, INK, lt);
    car.style.setProperty("--line", line);
    if (sideCar) sideCar.style.setProperty("--line", line);
    pin0.style.setProperty("--paper", t.toFixed(4));
    const onPaper = t > 0.5;

    // The frame and the dimensions draw in after the first flip and fade before the second.
    const fade = 1 - ease(seg(q, 0.62, 0.7));
    frameRect.style.strokeDashoffset = 1 - ease(seg(q, 0.2, 0.36));
    frameRect.style.stroke = line;
    frameRect.parentNode.style.opacity = fade * seg(t, 0.85, 1);
    if (car.dimG) {
      car.dimG.style.opacity = fade * seg(t, 0.85, 1);
      car.dimLines.forEach((l, i) => {
        const p = ease(seg(q, 0.26 + i * 0.025, 0.38 + i * 0.025));
        if (l.classList.contains("cl")) l.style.opacity = p;
        else l.style.strokeDashoffset = 1 - p;
      });
      car.dimTexts.forEach((e, i) => (e.style.opacity = seg(q, 0.34 + i * 0.02, 0.4 + i * 0.02)));
    }

    // The words.
    const show = (e, a, b) => {
      const p = ease(seg(q, a, b)) * fade;
      e.style.opacity = onPaper ? p : 0;
      e.style.transform = `translate3d(0, ${(1 - ease(seg(q, a, b))) * 18}px, 0)`;
    };
    show(hello, 0.24, 0.36);
    show(tag, 0.3, 0.38);
    notesList.style.opacity = tag.style.opacity;
    notes.forEach((li, i) => show(li, 0.31 + i * 0.022, 0.4 + i * 0.022));
    show(block, 0.38, 0.46);
  }

  /* ---------- Scroll-driven scenes ---------- */
  function showStep(sc, i) {
    if (i === sc.active) return;
    const prev = sc.steps[sc.active];
    sc.active = i;
    if (prev) gsap.to(prev, { autoAlpha: 0, y: -14, duration: 0.45, ease: "power2.in", overwrite: true });
    const cur = sc.steps[i];
    if (cur) {
      gsap.fromTo(cur, { autoAlpha: 0, y: 22 }, { autoAlpha: 1, y: 0, duration: 0.9, delay: prev ? 0.3 : 0, ease: "expo.out", overwrite: true });
      gsap.fromTo(cur.children, { opacity: 0, y: 12 }, { opacity: 1, y: 0, duration: 0.9, delay: prev ? 0.34 : 0.04, stagger: 0.05, ease: "expo.out", overwrite: true });
    }
    sc.ticks.forEach((t, k) => t.classList.toggle("on", k === i));
  }

  // Zoom in log space so moves between parts feel even.
  const between = (a, b, t) => ({ tx: lerp(a.tx, b.tx, t), ty: lerp(a.ty, b.ty, t), s: Math.exp(lerp(Math.log(a.s), Math.log(b.s), t)) });

  function scene(sc) {
    const car = sc.car, N = sc.N;
    if (!sc.st || !car.cams) return;
    const seg = sc.st.progress * (N + 2 + sc.pre) - sc.pre;
    if (seg < 0) {
      sc.lastSeg = seg;
      introAt(1 + seg / sc.pre, car.cams[0]);
      sc.head.classList.remove("in");
      sc.rail.classList.remove("in");
      sc.pin.style.setProperty("--shade", 0);
      showStep(sc, -1);
      lens(car, 0, 0, 0);
      sc.leader.style.opacity = 0;
      return;
    }
    if (sc.pre && !(sc.lastSeg >= 0)) introAt(1, car.cams[0]);
    sc.lastSeg = seg;
    // Each car turns in as it draws, and turns away at the end into the next one.
    const inK = sc.pre ? 1 : ease(clamp(seg / 0.85)), outK = ease(clamp((seg - N - 1.45) / 0.55));
    const Wc = car.base.W;
    yaw(car, (0.1 + 0.9 * inK) * (1 - 0.9 * outK), (1 - inK) * Wc * 0.09 - outK * Wc * 0.09);
    draw(car, Math.min(inK, 1 - outK));
    sc.head.classList.toggle("in", seg > 0.12);
    sc.rail.classList.toggle("in", seg > 0.6 && seg < N + 1.35);

    // Segment 0 draws the car; 1..N visit each part; N+1 pulls back.
    let c, k = 0, step = -1;
    if (seg < 1) c = car.cams[0];
    else if (seg < N + 1) {
      const i = Math.floor(seg), f = seg - i;
      c = between(car.cams[i - 1], car.cams[i], ease(clamp(f / 0.42)));
      k = ease(clamp((f - 0.3) / 0.16)) * (1 - ease(clamp((f - 0.9) / 0.1)));
      step = f > 0.24 ? i - 1 : i - 2;
    } else c = between(car.cams[N], car.cams[0], ease(clamp((seg - N - 1) / 0.55)));
    camera(car, c);
    sc.pin.style.setProperty("--shade", clamp((c.s - 1) / 0.45).toFixed(3));
    showStep(sc, step);

    // Lens and leader on the current part.
    const cam = car.cams[step + 1];
    if (cam && step >= 0) {
      const R = Math.min(innerWidth, innerHeight) * (small() ? 0.2 : 0.17);
      lens(car, cam.x, cam.y, (R * k) / c.s);
      const b = car.base;
      const px = b.L + c.tx + c.s * (cam.x / car.vbW) * b.W;
      const py = b.T + c.ty + c.s * (cam.y / car.vbH) * b.H;
      const icon = sc.steps[step].querySelector(".icon").getBoundingClientRect();
      // The leader runs from the card's icon to the edge of the lens, never across it.
      let ax, ay, mx, my;
      if (small()) { ax = icon.left + icon.width / 2; ay = icon.top - 14; mx = ax; my = lerp(ay, py + R, 0.45); }
      else { ax = icon.right + 16; ay = icon.top + icon.height / 2; mx = lerp(ax, px - R, 0.45); my = ay; }
      const dx = mx - px, dy = my - py, dl = Math.hypot(dx, dy) || 1;
      const ex = px + (dx / dl) * R * k, ey = py + (dy / dl) * R * k;
      sc.path.setAttribute("d", `M${ax},${ay} L${mx},${my} L${ex},${ey}`);
      sc.path.style.strokeDashoffset = String(1 - k);
      sc.dot.setAttribute("cx", px); sc.dot.setAttribute("cy", py);
      sc.ring.setAttribute("cx", px); sc.ring.setAttribute("cy", py);
      sc.ring.setAttribute("r", R * k);
      sc.leader.style.opacity = k;
    } else {
      lens(car, 0, 0, 0);
      sc.leader.style.opacity = 0;
    }
  }

  let last = performance.now();
  function frame() {
    const now = performance.now(), dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    const v = lenis ? lenis.velocity : 0;

    // Cars on screen: wheels roll steadily, and faster with the scroll, like driving.
    for (const sc of scenes) {
      const r = sc.pin.getBoundingClientRect();
      if (r.bottom < 0 || r.top > innerHeight) continue;
      scene(sc);
      const car = sc.car, wake = sc.pre ? clamp(intro.p * 1.5) : 1;
      car.angle += car.spin * dt * (sc.pre ? 2.4 : 0.6) * wake + car.spin * dt * v * 0.06;
      turn(car, car.angle);
      if (sc.pre && sideCar && sideCar.wheels) { sideCar.angle = car.angle; turn(sideCar, car.angle); }
    }
  }

  /* ---------- Rubber band at the ends of the page ---------- */
  const page = document.getElementById("page");
  const band = { v: 0 };
  let release = 0, spring = null;
  const maxPull = () => innerHeight * 0.3;
  function applyBand() {
    page.style.transform = band.v ? `translate3d(0, ${-band.v}px, 0)` : "";
  }
  function pull(d) {
    if (spring) spring.kill();
    const m = maxPull();
    band.v = clamp(band.v + d * 0.42 * (1 - Math.abs(band.v) / m), -m, m);
    applyBand();
    clearTimeout(release);
    release = setTimeout(() => {
      spring = gsap.to(band, { v: 0, duration: 1.1, ease: "expo.out", onUpdate: applyBand });
    }, 110);
  }
  const atEnd = () => (lenis ? lenis.scroll >= lenis.limit - 1 : innerHeight + scrollY >= root.scrollHeight - 1);
  const atTop = () => (lenis ? lenis.scroll <= 0 : scrollY <= 0);
  if (!still) {
    addEventListener("wheel", (e) => {
      if ((e.deltaY > 0 && atEnd()) || (e.deltaY < 0 && atTop())) pull(e.deltaY);
    }, { passive: true });
    let ty = null;
    addEventListener("touchstart", (e) => (ty = e.touches[0].clientY), { passive: true });
    addEventListener("touchmove", (e) => {
      if (ty === null) return;
      const y = e.touches[0].clientY, d = ty - y;
      ty = y;
      if ((d > 0 && atEnd()) || (d < 0 && atTop())) pull(d * 1.6);
    }, { passive: true });
    addEventListener("touchend", () => (ty = null), { passive: true });
  }

  /* ---------- Email: a small box with the address and a copy button ---------- */
  const mailBtn = document.querySelector(".mailbtn"), pop = document.getElementById("mailpop");
  const setPop = (open) => { pop.hidden = !open; mailBtn.setAttribute("aria-expanded", String(open)); };
  mailBtn.addEventListener("click", (e) => { e.stopPropagation(); setPop(pop.hidden); });
  addEventListener("click", (e) => { if (!pop.hidden && !pop.contains(e.target)) setPop(false); });
  addEventListener("keydown", (e) => { if (e.key === "Escape") setPop(false); });
  for (const b of document.querySelectorAll("[data-copy]")) {
    const label = b.classList.contains("row") ? b.querySelector(".go-copy") : b;
    b.addEventListener("click", async (e) => {
      e.stopPropagation();
      const text = b.dataset.copy;
      try { await navigator.clipboard.writeText(text); }
      catch {
        const t = document.createElement("textarea");
        t.value = text; document.body.appendChild(t); t.select();
        document.execCommand("copy"); t.remove();
      }
      label.textContent = "Copied";
      clearTimeout(b.reset);
      b.reset = setTimeout(() => (label.textContent = "Copy"), 1600);
    });
  }

  /* ---------- Start ---------- */
  // The first car starts as soon as it and the fonts are in; the rest load behind it.
  const fonts = document.fonts ? document.fonts.ready : Promise.resolve();
  const firstCar = Promise.all([loadCar(heroCar), sideCar ? loadCar(sideCar) : null]).then(([c]) => c);
  Promise.all([firstCar, fonts]).then(() => {
    layout();
    if (still) return;
    first.st = ScrollTrigger.create({ trigger: first.sec, start: "top top", end: "bottom bottom" });
    gsap.ticker.add(frame);
    heroIntro();
  });
  Promise.all([firstCar, ...scenes.filter((s) => !s.pre).map((s) => loadCar(s.car))]).then(() => {
    layout();
    if (still) return;
    for (const sc of scenes) if (!sc.st) sc.st = ScrollTrigger.create({ trigger: sc.sec, start: "top top", end: "bottom bottom" });
    gsap.from(".contact h2, .contact li", { y: 40, opacity: 0, duration: 1.2, stagger: 0.08, ease: "expo.out", scrollTrigger: { trigger: ".contact", start: "top 70%" } });
    gsap.from(".last h2", { yPercent: 30, opacity: 0, duration: 1.6, ease: "expo.out", scrollTrigger: { trigger: ".last", start: "top 60%" } });
    ScrollTrigger.refresh();
    addEventListener("resize", () => { layout(); ScrollTrigger.refresh(); });
  });
}
