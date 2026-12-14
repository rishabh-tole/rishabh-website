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
    el.photo.src = base + ".webp";
    el.paths = [...svg.querySelectorAll("path")];
    for (const p of el.paths) {
      p.setAttribute("pathLength", "1");
      p.style.strokeDasharray = "1 1";
      p.twins = [];
    }
    wheels(el);
    el.drawn = -1;
    draw(el, still ? 1 : 0);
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
    for (const [k, v] of Object.entries({ x: -1e4, y: -1e4, width: 3e4, height: 3e4 })) mask.setAttribute(k, v);
    mask.innerHTML = `<rect x="-10000" y="-10000" width="30000" height="30000" fill="#fff"/>`;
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

  /* ---------- Layout ---------- */
  function layout() {
    const vw = innerWidth, vh = innerHeight;
    if (heroCar.vbW) {
      const W = small() ? vw * 1.02 : Math.min(1240, vw * 0.9);
      place(heroCar, W, vw / 2, vh * 0.6);
    }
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

  // Hero lens follows the pointer, like sobl's.
  const hl = { x: 0, y: 0, tx: 0, ty: 0, open: false, k: 0 };
  const hero = document.querySelector(".hero");
  hero.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse" && !e.buttons) return;
    const r = heroCar.getBoundingClientRect();
    hl.tx = ((e.clientX - r.left) / r.width) * heroCar.vbW;
    hl.ty = ((e.clientY - r.top) / r.height) * heroCar.vbH;
    if (hl.k === 0) { hl.x = hl.tx; hl.y = hl.ty; }
    hl.open = intro.p > 0.7;
  });
  hero.addEventListener("pointerleave", () => (hl.open = false));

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

    // Hero: wheels roll steadily; the lens follows the pointer.
    hl.x += (hl.tx - hl.x) * 0.16;
    hl.y += (hl.ty - hl.y) * 0.16;
    hl.k = clamp(hl.k + (hl.open ? 0.06 : -0.08));
    if (heroCar.vbW) {
      const scale = heroCar.getBoundingClientRect().width / heroCar.offsetWidth || 1;
      lens(heroCar, hl.x, hl.y, (ease(hl.k) * Math.min(innerWidth, innerHeight) * 0.16) / scale);
      heroCar.angle += heroCar.spin * dt * (3.2 + Math.abs(v) * 0.08) * clamp(intro.p * 1.5);
      turn(heroCar, heroCar.angle);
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
  const under = document.querySelector(".under");
  const band = { v: 0 };
  let release = 0, spring = null;
  const maxPull = () => innerHeight * 0.3;
  function applyBand() {
    page.style.transform = band.v ? `translate3d(0, ${-band.v}px, 0)` : "";
    under.style.setProperty("--o", clamp(band.v / (maxPull() * 0.55)).toFixed(3));
  }
  function pull(d) {
    if (spring) spring.kill();
    const m = maxPull();
    band.v = clamp(band.v + d * 0.42 * (1 - Math.abs(band.v) / m), -m, m);
    applyBand();
    clearTimeout(release);
    release = setTimeout(() => {
      spring = gsap.to(band, { v: 0, duration: 1.25, ease: "elastic.out(1, 0.42)", onUpdate: applyBand });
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
  Promise.all([heroCar, ...scenes.map((s) => s.car)].map(loadCar)).then(() => {
    layout();
    if (still) return;
    for (const sc of scenes) sc.st = ScrollTrigger.create({ trigger: sc.sec, start: "top top", end: "bottom bottom" });
    gsap.to(".hero .name", { yPercent: -60, opacity: 0, ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true } });
    gsap.to(".hero .lede, .hero .cue", { opacity: 0, ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "30% top", scrub: true } });
    gsap.to(heroCar, { y: -innerHeight * 0.16, scale: 1.08, transformOrigin: "50% 50%", ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true } });
    gsap.from(".contact h2, .contact li", { y: 40, opacity: 0, duration: 1.2, stagger: 0.08, ease: "expo.out", scrollTrigger: { trigger: ".contact", start: "top 70%" } });
    gsap.from(".last h2", { yPercent: 30, opacity: 0, duration: 1.6, ease: "expo.out", scrollTrigger: { trigger: ".last", start: "top 60%" } });
    (document.fonts ? document.fonts.ready : Promise.resolve()).then(heroIntro);
    gsap.ticker.add(frame);
    addEventListener("resize", () => { layout(); ScrollTrigger.refresh(); });
  });
}
