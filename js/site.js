{
  const root = document.documentElement;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (still) root.classList.add("still");

  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const ease = (t) => t * t * (3 - 2 * t);
  const easeOut = (t) => 1 - (1 - t) ** 3;
  const lerp = (a, b, t) => a + (b - a) * t;
  const small = () => innerWidth <= 760;

  /* ---------- Cars: inline the traced SVG so each line can draw itself ---------- */
  async function loadCar(el) {
    const base = el.dataset.src;
    const text = await fetch(base + ".svg").then((r) => r.text());
    el.insertAdjacentHTML("afterbegin", text);
    const svg = el.querySelector("svg");
    const vb = svg.viewBox.baseVal;
    el.vbW = vb.width;
    el.vbH = vb.height;
    el.style.aspectRatio = `${vb.width} / ${vb.height}`;
    el.svg = svg;
    el.photo = el.querySelector(".photo");
    el.photo.src = base + ".webp";
    el.paths = [...svg.querySelectorAll("path")];
    for (const p of el.paths) {
      p.setAttribute("pathLength", "1");
      p.style.strokeDasharray = "1 1";
    }
    el.drawn = -1;
    draw(el, still ? 1 : 0);
    return el;
  }

  // Lines draw in their stored order (outline first, then longest), overlapping.
  function draw(el, p) {
    p = clamp(p);
    if (!el.paths || Math.abs(p - el.drawn) < 1e-4) return;
    el.drawn = p;
    const n = el.paths.length;
    for (let i = 0; i < n; i++) {
      const t = clamp((p - (i / n) * 0.62) / 0.38);
      el.paths[i].style.strokeDashoffset = String(1 - easeOut(t));
    }
  }

  // Place a car: width W, centred on (cx, cy) in viewport pixels. Returns its base box.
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
  // the photo underneath is a bitmap and simply moves with it.
  function camera(el, c) {
    const k = el.vbW / el.base.W;
    el.svg.setAttribute("viewBox", `${(-c.tx * k) / c.s} ${(-c.ty * k) / c.s} ${el.vbW / c.s} ${el.vbH / c.s}`);
    el.photo.style.transform = `translate3d(${c.tx}px, ${c.ty}px, 0) scale(${c.s})`;
  }

  const heroCar = document.getElementById("hero-car");
  const swCar = document.getElementById("sw-car");
  const graspCar = document.getElementById("grasp-car");
  const sw = document.getElementById("solidworks");
  const steps = [...sw.querySelectorAll(".steps li")];
  const pin = sw.querySelector(".pin");
  const N = steps.length;
  const leader = sw.querySelector(".leader");
  const leaderPath = leader.querySelector("path");
  const leaderDot = leader.querySelector(".dot");
  const leaderRing = leader.querySelector(".ring");
  leaderPath.setAttribute("pathLength", "1");
  leaderPath.style.strokeDasharray = "1 1";

  /* ---------- Rail: one tick per part ---------- */
  const rail = sw.querySelector(".rail");
  steps.forEach((li, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `<span>${String(i + 1).padStart(2, "0")} ${li.querySelector(".part").textContent}</span><i></i>`;
    b.setAttribute("aria-label", li.querySelector(".part").textContent);
    b.addEventListener("click", () => {
      const st = sw.st;
      if (!st) return;
      const y = st.start + ((i + 1.62) / (N + 2)) * (st.end - st.start);
      lenis ? lenis.scrollTo(y, { duration: 1.6 }) : scrollTo(0, y);
    });
    rail.appendChild(b);
  });
  const ticks = [...rail.children];

  /* ---------- Smooth scroll ---------- */
  let lenis = null;
  gsap.registerPlugin(ScrollTrigger);
  if (!still) {
    lenis = new Lenis({ lerp: 0.085, anchors: true });
    lenis.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((t) => lenis.raf(t * 1000));
    gsap.ticker.lagSmoothing(0);
  }

  /* ---------- Layout ---------- */
  function layout() {
    const vw = innerWidth, vh = innerHeight;
    if (heroCar.vbW) {
      const W = small() ? vw * 1.02 : Math.min(1240, vw * 0.9);
      place(heroCar, W, vw / 2, small() ? vh * 0.6 : vh * 0.6);
    }
    if (still) return;
    if (swCar.vbW) {
      const W = small() ? vw * 0.98 : Math.min(1120, vw * 0.6);
      place(swCar, W, small() ? vw / 2 : vw * 0.6, small() ? vh * 0.46 : vh * 0.52);
      // Each part's camera: scale, and the shift that lands the part on the focus point.
      const fx = small() ? vw * 0.5 : vw * 0.63, fy = small() ? vh * 0.44 : vh * 0.47;
      swCar.cams = [{ tx: 0, ty: 0, s: 1 }].concat(steps.map((li) => {
        const s = +li.dataset.s * (small() ? 1.05 : 1);
        const u = (+li.dataset.x / swCar.vbW) * swCar.base.W, v = (+li.dataset.y / swCar.vbH) * swCar.base.H;
        return { tx: fx - swCar.base.L - s * u, ty: fy - swCar.base.T - s * v, s, x: +li.dataset.x, y: +li.dataset.y };
      }));
    }
    if (graspCar.vbW) {
      const W = small() ? vw * 1.05 : Math.min(1280, vw * 0.78);
      place(graspCar, W, vw / 2, small() ? vh * 0.42 : vh * 0.46);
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
  let active = -1;
  function showStep(i) {
    if (i === active) return;
    const prev = steps[active];
    active = i;
    if (prev) gsap.to(prev, { autoAlpha: 0, y: -14, duration: 0.45, ease: "power2.in", overwrite: true });
    const cur = steps[i];
    if (cur) {
      gsap.fromTo(cur, { autoAlpha: 0, y: 22 }, { autoAlpha: 1, y: 0, duration: 0.9, delay: prev ? 0.3 : 0, ease: "expo.out", overwrite: true });
      gsap.fromTo(cur.children, { opacity: 0, y: 12 }, { opacity: 1, y: 0, duration: 0.9, delay: prev ? 0.34 : 0.04, stagger: 0.05, ease: "expo.out", overwrite: true });
    }
    ticks.forEach((t, k) => t.classList.toggle("on", k === i));
  }

  function camAt(q) {
    const c = swCar.cams, i = Math.floor(clamp(q, 0, c.length - 1.0001)), f = q - i;
    const a = c[i], b = c[Math.min(i + 1, c.length - 1)];
    // Zoom in log space so moves between parts feel even.
    const s = Math.exp(lerp(Math.log(a.s), Math.log(b.s), f));
    return { tx: lerp(a.tx, b.tx, f), ty: lerp(a.ty, b.ty, f), s };
  }

  function frame() {
    // Hero lens
    hl.x += (hl.tx - hl.x) * 0.16;
    hl.y += (hl.ty - hl.y) * 0.16;
    hl.k = clamp(hl.k + (hl.open ? 0.06 : -0.08));
    if (heroCar.vbW) {
      const scale = heroCar.getBoundingClientRect().width / heroCar.offsetWidth || 1;
      lens(heroCar, hl.x, hl.y, (ease(hl.k) * Math.min(innerWidth, innerHeight) * 0.16) / scale);
    }

    // SOLIDWORKS: intro draw, one segment per part, then pull back.
    if (sw.st && swCar.cams) {
      const seg = sw.st.progress * (N + 2);
      const head = sw.querySelector(".head");
      draw(swCar, ease(clamp(seg / 0.85)));
      head.classList.toggle("in", seg > 0.12);
      rail.classList.toggle("in", seg > 0.6 && seg < N + 1.35);

      let q = 0, k = 0, step = -1;
      if (seg >= 1 && seg < N + 1) {
        const i = Math.floor(seg), f = seg - i;
        q = i - 1 + ease(clamp(f / 0.42));
        k = ease(clamp((f - 0.3) / 0.16)) * (1 - ease(clamp((f - 0.9) / 0.1)));
        step = f > 0.24 ? i - 1 : (i > 1 ? i - 2 : -1);
      } else if (seg >= N + 1) {
        q = N - ease(clamp((seg - N - 1) / 0.55)) * N;
      }
      // Leaving the last part, pull straight back to the whole car.
      const c = seg >= N + 1 ? (() => {
        const t = ease(clamp((seg - N - 1) / 0.55)), a = swCar.cams[N], o = swCar.cams[0];
        return { tx: lerp(a.tx, o.tx, t), ty: lerp(a.ty, o.ty, t), s: Math.exp(lerp(Math.log(a.s), 0, t)) };
      })() : camAt(q);
      camera(swCar, c);
      pin.style.setProperty("--shade", clamp((c.s - 1) / 0.45).toFixed(3));
      showStep(step);

      // Lens and leader on the current part.
      const cam = swCar.cams[step + 1];
      if (cam && step >= 0) {
        const R = Math.min(innerWidth, innerHeight) * (small() ? 0.2 : 0.17);
        lens(swCar, cam.x, cam.y, (R * k) / c.s);
        const b = swCar.base;
        const px = b.L + c.tx + c.s * (cam.x / swCar.vbW) * b.W;
        const py = b.T + c.ty + c.s * (cam.y / swCar.vbH) * b.H;
        const card = steps[step].querySelector(".icon").getBoundingClientRect();
        let d;
        if (small()) {
          const ax = card.left + card.width / 2, ay = card.top - 14;
          d = `M${ax},${ay} L${ax},${lerp(ay, py, 0.4)} L${px},${py + R * k}`;
        } else {
          const ax = card.right + 16, ay = card.top + card.height / 2, mx = lerp(ax, px - R * k, 0.4);
          d = `M${ax},${ay} L${mx},${ay} L${px - R * k * 0.72},${py + R * k * 0.69}`;
        }
        leaderPath.setAttribute("d", d);
        leaderPath.style.strokeDashoffset = String(1 - k);
        leaderDot.setAttribute("cx", px); leaderDot.setAttribute("cy", py);
        leaderRing.setAttribute("cx", px); leaderRing.setAttribute("cy", py);
        leaderRing.setAttribute("r", R * k);
        leader.style.opacity = k;
      } else {
        lens(swCar, 0, 0, 0);
        leader.style.opacity = 0;
      }
    }

    // GRASP placeholder: draws in while it drifts across.
    if (graspCar.st) {
      const p = graspCar.st.progress;
      draw(graspCar, ease(clamp((p - 0.04) / 0.5)));
      graspCar.style.transform = `translate3d(${lerp(6, -6, p) * innerWidth / 100}px, 0, 0)`;
      document.querySelector("#grasp .head").classList.toggle("in", p > 0.28);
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
  Promise.all([heroCar, swCar, graspCar].map(loadCar)).then(() => {
    layout();
    if (still) return;
    sw.st = ScrollTrigger.create({ trigger: sw, start: "top top", end: "bottom bottom" });
    graspCar.st = ScrollTrigger.create({ trigger: "#grasp", start: "top 70%", end: "bottom bottom" });
    gsap.to(".hero .name", { yPercent: -60, opacity: 0, ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true } });
    gsap.to(".hero .lede, .hero .cue", { opacity: 0, ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "30% top", scrub: true } });
    gsap.to(heroCar, { y: -innerHeight * 0.16, scale: 1.08, transformOrigin: "50% 50%", ease: "none", scrollTrigger: { trigger: ".hero", start: "top top", end: "bottom top", scrub: true } });
    gsap.from(".contact h2, .contact li", { y: 40, opacity: 0, duration: 1.2, stagger: 0.08, ease: "expo.out", scrollTrigger: { trigger: ".contact", start: "top 70%" } });
    (document.fonts ? document.fonts.ready : Promise.resolve()).then(heroIntro);
    gsap.ticker.add(frame);
    addEventListener("resize", () => { layout(); ScrollTrigger.refresh(); });
  });
}
