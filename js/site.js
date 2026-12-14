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
      p.twins = [];
    }
    wheels(el);
    el.drawn = -1;
    draw(el, still ? 1 : 0);
    if (el.dataset.dims) dims(el);
    el.classList.add("ready");
    return el;
  }

  // Wheels: the lines inside each rim are copied into a group clipped to the rim and
  // turned about the wheel's own axis (a circle seen as an ellipse); the originals are
  // masked out there. Lines outside the rims never move.
  function wheels(el) {
    const list = JSON.parse(el.dataset.wheels || "[]");
    el.wheels = [];
    el.angle = 0;
    el.spin = +(el.dataset.dir || 1);
    if (!list.length) return;
    const id = "w" + uid++;
    const defs = document.createElementNS(NS, "defs");
    const mask = document.createElementNS(NS, "mask");
    mask.id = id + "m";
    mask.setAttribute("maskUnits", "userSpaceOnUse");
    const box = { x: -el.vbW * 0.25, y: -el.vbH * 0.25, width: el.vbW * 1.5, height: el.vbH * 1.5 };
    for (const [k, v] of Object.entries(box)) mask.setAttribute(k, v);
    mask.innerHTML = `<rect x="${box.x}" y="${box.y}" width="${box.width}" height="${box.height}" fill="#fff"/>`;
    defs.appendChild(mask);
    const body = document.createElementNS(NS, "g");
    body.setAttribute("mask", `url(#${id}m)`);
    el.paths.forEach((p) => body.appendChild(p));
    el.svg.append(defs, body);

    list.forEach(([cx, cy, rx, ry, deg], i) => {
      const r = 0.97, rot = `rotate(${deg} ${cx} ${cy})`;
      mask.insertAdjacentHTML("beforeend", `<ellipse cx="${cx}" cy="${cy}" rx="${rx * r}" ry="${ry * r}" transform="${rot}" fill="#000"/>`);
      const clip = document.createElementNS(NS, "clipPath");
      clip.id = `${id}c${i}`;
      clip.innerHTML = `<ellipse cx="${cx}" cy="${cy}" rx="${rx * r}" ry="${ry * r}" transform="${rot}"/>`;
      defs.appendChild(clip);
      const outer = document.createElementNS(NS, "g");
      outer.setAttribute("clip-path", `url(#${id}c${i})`);
      const spin = document.createElementNS(NS, "g");
      outer.appendChild(spin);
      const m = Math.max(rx, ry);
      for (const p of el.paths) {
        const b = p.getBBox();
        if (b.x > cx + m || b.x + b.width < cx - m || b.y > cy + m || b.y + b.height < cy - m) continue;
        const c = p.cloneNode();
        p.twins.push(c);
        spin.appendChild(c);
      }
      el.svg.appendChild(outer);
      const a = (deg * Math.PI) / 180;
      el.wheels.push({ g: spin, cx, cy, E: [Math.cos(a) * rx, -Math.sin(a) * ry, Math.sin(a) * rx, Math.cos(a) * ry] });
    });
  }

  // Turn every wheel by angle t: M = E R(t) E^-1, about the wheel's centre.
  function turn(el, t) {
    if (!el.wheels || !el.wheels.length) return;
    const c = Math.cos(t), s = Math.sin(t);
    for (const w of el.wheels) {
      const [a, b, d, e] = w.E, det = a * e - b * d;
      const ia = e / det, ib = -b / det, id = -d / det, ie = a / det;
      const r0 = a * c + b * s, r1 = -a * s + b * c, r2 = d * c + e * s, r3 = -d * s + e * c;
      const m00 = r0 * ia + r1 * id, m01 = r0 * ib + r1 * ie, m10 = r2 * ia + r3 * id, m11 = r2 * ib + r3 * ie;
      const tx = w.cx - (m00 * w.cx + m01 * w.cy), ty = w.cy - (m10 * w.cx + m11 * w.cy);
      w.g.setAttribute("transform", `matrix(${m00} ${m10} ${m01} ${m11} ${tx} ${ty})`);
    }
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
      for (const t of el.paths[i].twins) t.style.strokeDashoffset = v;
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
      car: sec.querySelector(".car"),
      head: sec.querySelector(".head"),
      steps: [...sec.querySelectorAll(".steps li")],
      leader: sec.querySelector(".leader"),
      rail: sec.querySelector(".rail"),
      active: -1,
    };
    sc.N = sc.steps.length;
    sc.path = sc.leader.querySelector("path");
    sc.dot = sc.leader.querySelector(".dot");
    sc.ring = sc.leader.querySelector(".ring");
    sc.path.setAttribute("pathLength", "1");
    sc.path.style.strokeDasharray = "1 1";
    sec.style.setProperty("--parts", sc.N);
    sc.ticks = sc.steps.map((li, i) => {
      const b = document.createElement("button");
      b.type = "button";
      const part = li.querySelector(".part").textContent;
      b.innerHTML = `<span>${String(i + 1).padStart(2, "0")} ${part}</span><i></i>`;
      b.setAttribute("aria-label", part);
      b.addEventListener("click", () => {
        if (!sc.st) return;
        const y = sc.st.start + ((i + 1.62) / (sc.N + 2)) * (sc.st.end - sc.st.start);
        lenis ? lenis.scrollTo(y, { duration: 1.6 }) : scrollTo(0, y);
      });
      sc.rail.appendChild(b);
      return b;
    });
    return sc;
  });

  const heroCar = document.getElementById("hero-car");
  const sideCar = document.getElementById("side-car");
  const introSec = document.querySelector(".intro");
  const about = document.querySelector(".about");
  const frameRect = document.querySelector(".frame rect");
  const nameEl = document.querySelector(".name");
  const hint = document.querySelector(".hint");
  const hello = document.querySelector(".hello");
  const tag = document.querySelector(".notes .tag");
  const notes = [...document.querySelectorAll(".notes li")];
  const block = document.querySelector(".block");

  /* ---------- Layout ---------- */
  function layout() {
    const vw = innerWidth, vh = innerHeight;
    if (heroCar.vbW) {
      const W = small() ? vw * 1.02 : Math.min(1240, vw * 0.9);
      place(heroCar, W, vw / 2, vh * 0.6);
    }
    if (sideCar.vbW) {
      // On the sheet: right of the text on wide screens, between headline and notes on phones.
      if (small()) place(sideCar, vw * 0.84, vw * 0.47, vh * 0.43);
      else place(sideCar, Math.min(860, vw * 0.5), vw * 0.6, vh * 0.43);
    }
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
  }

  /* ---------- Hero ---------- */
  const name = document.querySelectorAll(".name span");
  const intro = { p: 0 };
  function heroIntro() {
    if (still) return;
    gsap.fromTo(name, { yPercent: 40, opacity: 0 }, { yPercent: 0, opacity: 1, duration: 1.6, stagger: 0.1, ease: "expo.out" });
    gsap.fromTo(".lede, .cue", { opacity: 0 }, { opacity: 1, duration: 1.4, delay: 1.4, ease: "power2.out" });
    gsap.to(intro, { p: 1, duration: 3.2, delay: 0.25, ease: "power2.inOut", onUpdate: () => draw(heroCar, intro.p) });
  }

  /* ---------- Intro: the car turns side-on and becomes the about sheet ---------- */
  const seg = (p, a, b) => clamp((p - a) / (b - a));
  let introST = null;
  const ink = [242, 242, 240], dark = [22, 22, 22];
  function introAt(p) {
    // The name lifts away and the front view swings out.
    const n = ease(seg(p, 0.02, 0.13));
    nameEl.style.transform = `translate3d(0, ${-n * 70}px, 0)`;
    nameEl.style.opacity = 1 - n;
    hint.style.opacity = 1 - seg(p, 0, 0.05);
    const t = ease(seg(p, 0.05, 0.32));
    heroCar.style.transform = `perspective(1500px) rotateY(${-74 * t}deg) scale(${1 - 0.1 * t})`;
    heroCar.style.opacity = 1 - seg(p, 0.15, 0.27);
    heroCar.style.visibility = p > 0.27 ? "hidden" : "";

    // Once flat, drop the 3D transform so the browser paints the sheet as plain 2D.
    // The side view swings in from where the front view was, then settles on the sheet.
    if (sideCar.base && heroCar.base) {
      const h = heroCar.base, b = sideCar.base, m = ease(seg(p, 0.12, 0.5));
      const k0 = (h.W * 0.92) / b.W;
      const dx = (h.L + h.W / 2 - (b.L + b.W / 2)) * (1 - m), dy = (h.T + h.H / 2 - (b.T + b.H / 2)) * (1 - m);
      const turnBit = t < 1 ? ` perspective(1500px) rotateY(${62 * (1 - t)}deg)` : "";
      sideCar.style.transform = m < 1 || t < 1 ? `translate(${dx}px, ${dy}px) scale(${lerp(k0, 1, m)})${turnBit}` : "none";
      sideCar.style.opacity = seg(p, 0.13, 0.24);
      draw(sideCar, ease(seg(p, 0.13, 0.42)));
    }

    // Black turns to paper, white lines to ink.
    const w = ease(seg(p, 0.3, 0.46));
    const c = ink.map((v, i) => Math.round(lerp(v, dark[i], w)));
    sideCar.style.setProperty("--line", `rgb(${c})`);
    about.style.setProperty("--paper", w);
    frameRect.style.strokeDashoffset = 1 - ease(seg(p, 0.38, 0.56));
    if (sideCar.dimLines) {
      sideCar.dimLines.forEach((l, i) => {
        const q = ease(seg(p, 0.42 + i * 0.03, 0.54 + i * 0.03));
        if (l.classList.contains("cl")) l.style.opacity = q;
        else l.style.strokeDashoffset = 1 - q;
      });
      sideCar.dimTexts.forEach((e, i) => (e.style.opacity = seg(p, 0.5 + i * 0.03, 0.56 + i * 0.03)));
    }

    // The words.
    const show = (e, a, b) => {
      const q = ease(seg(p, a, b));
      e.style.opacity = q;
      e.style.transform = `translate3d(0, ${(1 - q) * 18}px, 0)`;
    };
    show(hello, 0.46, 0.56);
    show(tag, 0.52, 0.58);
    notes.forEach((li, i) => show(li, 0.54 + i * 0.025, 0.62 + i * 0.025));
    show(block, 0.6, 0.68);

    // Then the whole sheet fades back to black for the projects.
    about.style.opacity = 1 - ease(seg(p, 0.88, 0.985));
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
    const seg = sc.st.progress * (N + 2);
    draw(car, ease(clamp(seg / 0.85)));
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

    // Intro: the first car's wheels roll steadily, then the sheet's.
    const ip = introST ? introST.progress : 0;
    if (ip < 1) {
      introAt(ip);
      if (heroCar.vbW) {
        heroCar.angle += heroCar.spin * dt * (3.2 + Math.abs(v) * 0.08) * clamp(intro.p * 1.5);
        turn(heroCar, heroCar.angle);
      }
      if (sideCar.vbW) {
        sideCar.angle += sideCar.spin * dt * (1.4 + Math.abs(v) * 0.06);
        turn(sideCar, sideCar.angle);
      }
    }

    // Project cars: wheels roll with the scroll, like driving.
    for (const sc of scenes) {
      const r = sc.pin.getBoundingClientRect();
      if (r.bottom < 0 || r.top > innerHeight) continue;
      scene(sc);
      sc.car.angle += sc.car.spin * dt * (0.5 + v * 0.06);
      turn(sc.car, sc.car.angle);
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

  /* ---------- Start ---------- */
  // The first car starts as soon as it and the fonts are in; the rest load behind it.
  const fonts = document.fonts ? document.fonts.ready : Promise.resolve();
  const first = loadCar(heroCar);
  Promise.all([first, fonts]).then(() => {
    layout();
    if (still) return;
    introST = ScrollTrigger.create({ trigger: introSec, start: "top top", end: "bottom bottom" });
    gsap.ticker.add(frame);
    heroIntro();
  });
  Promise.all([first, loadCar(sideCar), ...scenes.map((s) => loadCar(s.car))]).then(() => {
    layout();
    if (still) { draw(sideCar, 1); return; }
    for (const sc of scenes) sc.st = ScrollTrigger.create({ trigger: sc.sec, start: "top top", end: "bottom bottom" });
    gsap.from(".contact h2, .contact li", { y: 40, opacity: 0, duration: 1.2, stagger: 0.08, ease: "expo.out", scrollTrigger: { trigger: ".contact", start: "top 70%" } });
    gsap.from(".last h2", { yPercent: 30, opacity: 0, duration: 1.6, ease: "expo.out", scrollTrigger: { trigger: ".last", start: "top 60%" } });
    ScrollTrigger.refresh();
    addEventListener("resize", () => { layout(); ScrollTrigger.refresh(); });
  });
}
