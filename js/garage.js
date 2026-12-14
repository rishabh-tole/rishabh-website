/* The drive: builds every drawing and ties it to scroll. */
(function () {
  const C = window.CARS;
  const root = document.documentElement;
  const valet = root.classList.contains("valet");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- Things that work in every mode ---------- */
  const valetBtn = document.querySelector(".valet-toggle");
  valetBtn.setAttribute("aria-pressed", String(valet));
  valetBtn.addEventListener("click", () => {
    localStorage.setItem("valet", valet ? "off" : "on");
    location.reload();
  });

  // Radio presets
  const tabs = [...document.querySelectorAll(".presets [role=tab]")];
  const selectTab = (tab) => {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    });
  };
  tabs.forEach((t, i) => {
    t.tabIndex = i === 0 ? 0 : -1;
    t.addEventListener("click", () => selectTab(t));
    t.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!d) return;
      const next = tabs[(i + d + tabs.length) % tabs.length];
      next.focus();
      selectTab(next);
    });
  });

  // Arranger staff: four voices, block chords
  const staff = document.querySelector(".staff");
  if (staff) {
    let s = "";
    const chords = [[0, 2, 4, 7], [1, 3, 5, 8], [0, 3, 5, 9], [-1, 2, 4, 6]];
    for (let v = 0; v < 4; v++) {
      const top = 12 + v * 34;
      for (let l = 0; l < 5; l++) s += `<line x1="10" x2="310" y1="${top + l * 5}" y2="${top + l * 5}"/>`;
      chords.forEach((c, i) => {
        const y = top + 20 - c[3 - v] * 2.5;
        s += `<ellipse class="note" cx="${70 + i * 66}" cy="${y}" rx="5" ry="3.6" transform="rotate(-20 ${70 + i * 66} ${y})"/>`;
      });
    }
    staff.innerHTML = s;
  }

  // Key fob blinks when you reach for a key
  const keys = document.querySelector(".keys");
  keys.querySelectorAll(".key-buttons a").forEach((a) => {
    const chirp = () => {
      keys.classList.remove("chirp");
      void keys.offsetWidth;
      keys.classList.add("chirp");
    };
    a.addEventListener("mouseenter", chirp);
    a.addEventListener("focus", chirp);
  });

  if (valet) return; // Valet mode: plain text, no drawings.

  gsap.registerPlugin(ScrollTrigger, DrawSVGPlugin, MotionPathPlugin, SplitText);
  if (!reduced) root.classList.add("js-drive");

  /* ---------- Smooth scrolling ---------- */
  if (!reduced) {
    const lenis = new Lenis({ autoRaf: false, anchors: { offset: 0 } });
    lenis.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((t) => lenis.raf(t * 1000));
    gsap.ticker.lagSmoothing(0);
  }

  const DEFS = `<defs>
    <linearGradient id="beam-grad" x1="0" x2="1" y1="0" y2="0">
      <stop offset="0" stop-color="#ffc857" stop-opacity="0.55"/>
      <stop offset="1" stop-color="#ffc857" stop-opacity="0"/>
    </linearGradient>
  </defs>`;
  const SHAPES = "path, rect, circle, line, ellipse";
  const svgEl = (tag, attrs, parent) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(el);
    return el;
  };
  const spinDeg = (dist, r) => (dist / (2 * Math.PI * r)) * 360;

  function buildStage(svg, type, plateText, id) {
    svg.innerHTML = `${DEFS}
      <line class="ground" x1="-40" y1="${C.GROUND}" x2="1040" y2="${C.GROUND}"/>
      <g class="fx-back"></g>
      <g class="mover">${C.carMarkup(type, plateText)}</g>
      <g class="fx-front"></g>
      <g class="labels"></g>`;
    svg.querySelector(".car").id = `car-${id}`;
  }

  /* ---------- Hero ---------- */
  (function hero() {
    const svg = document.getElementById("hero-svg");
    buildStage(svg, "roadster", "RT", "hero");
    const mover = svg.querySelector(".mover");
    const car = svg.querySelector(".car");
    const plate = car.querySelector(".plate");
    gsap.set(plate, { scaleX: 0.1, scaleY: 0.6, transformOrigin: "50% 50%" });

    const front = svg.querySelector(".fx-front");
    front.innerHTML = `
      <g class="dims">
        <path class="dim" d="M200,372 L813,372 M200,362 L200,382 M813,362 L813,382"/>
        <text class="dim-text" x="506" y="400" text-anchor="middle">4,130</text>
        <path class="dim" d="M862,186 L862,330 M852,186 L872,186 M852,330 L872,330"/>
        <text class="dim-text" x="880" y="264">1,140</text>
        <path class="dim" d="M305,-10 L705,-10 M305,-20 L305,0 M705,-20 L705,0"/>
        <text class="dim-text" x="505" y="-20" text-anchor="middle">Wheelbase 2,500</text>
      </g>`;
    const beam = svgEl("path", { class: "beam", d: "M815,262 L1200,190 L1200,330 Z", opacity: 0 });
    mover.insertBefore(beam, car);

    const shapes = car.querySelectorAll(SHAPES);
    const dims = front.querySelectorAll(".dim");
    const name = new SplitText(".hero-name", { type: "chars" });

    if (reduced) return;
    gsap.timeline({ defaults: { ease: "power2.out" } })
      .from(shapes, { drawSVG: "0%", duration: 2.2, stagger: { amount: 0.6 }, ease: "power1.inOut" }, 0)
      .from(car.querySelectorAll(".shell, .tire, .plate rect, text"), { fillOpacity: 0, opacity: 0, duration: 0.6 }, 2.2)
      .from(dims, { drawSVG: "50% 50%", duration: 0.8, stagger: 0.15 }, 1.6)
      .from(front.querySelectorAll(".dim-text"), { opacity: 0, duration: 0.5, stagger: 0.15 }, 2.0)
      .from(name.chars, { yPercent: 60, opacity: 0, duration: 0.7, stagger: 0.035 }, 0.2)
      .from(".hero-line, .hero-hint, .legend", { opacity: 0, y: 14, duration: 0.7, stagger: 0.12 }, 1.2);

    const spins = car.querySelectorAll(".spin");
    const tl = gsap.timeline({ defaults: { ease: "none" } })
      .to(beam, { opacity: 1, duration: 0.25 }, 0)
      .to(front.querySelector(".dims"), { opacity: 0, duration: 0.2 }, 0.05)
      .to(".hero-hint", { opacity: 0, duration: 0.15 }, 0)
      .to(mover, { x: 1300, duration: 0.75, ease: "power2.in" }, 0.25)
      .to(spins, { rotation: spinDeg(1300, 40), transformOrigin: "50% 50%", duration: 0.75, ease: "power2.in" }, 0.25);
    ScrollTrigger.create({ trigger: ".hero", start: "top top", end: "+=90%", pin: true, scrub: 0.6, animation: tl });
  })();

  /* ---------- Project effects ---------- */
  const FX = {
    // SOLIDWORKS: the drawing dimensions itself, then shows a section cut.
    drafting({ tl, car, front, starts, back }) {
      front.innerHTML = `
        <g class="dims">
          <path class="dim" d="M175,372 L830,372 M175,362 L175,382 M830,362 L830,382"/>
          <text class="dim-text" x="502" y="400" text-anchor="middle">4,560</text>
          <path class="dim" d="M880,146 L880,330 M870,146 L890,146 M870,330 L890,330"/>
          <text class="dim-text" x="898" y="244">1,290</text>
        </g>
        <g class="cut">
          <line class="note" x1="0" y1="120" x2="0" y2="345" stroke-dasharray="26 6 4 6"/>
          <text class="note-text" x="-8" y="112" text-anchor="middle">A</text>
          <text class="note-text" x="-8" y="372" text-anchor="middle">A</text>
        </g>`;
      const body = car.querySelector(".body");
      const shell = body.querySelector(".shell");
      const clip = svgEl("clipPath", { id: "clip-sw" }, back.ownerSVGElement.querySelector("defs"));
      svgEl("path", { d: shell.getAttribute("d") }, clip);
      const hatch = svgEl("g", { class: "hatch", "clip-path": "url(#clip-sw)", opacity: 0 }, body);
      for (let x = 60; x < 900; x += 16) svgEl("line", { x1: x, y1: 330, x2: x + 190, y2: 140 }, hatch);
      const tag = svgEl("text", { class: "note-text", x: 846, y: 262, opacity: 0 }, body);
      tag.textContent = "Section A–A";

      const cut = front.querySelector(".cut");
      tl.from(front.querySelectorAll(".dim"), { drawSVG: "50% 50%", duration: 0.6, stagger: 0.1 }, 1.9)
        .from(front.querySelectorAll(".dim-text"), { opacity: 0, duration: 0.3 }, 2.2)
        .fromTo(cut, { x: 175, opacity: 0 }, { x: 512, opacity: 1, duration: 0.8 }, 2.2)
        .to([hatch, tag], { opacity: 1, duration: 0.4 }, starts.body + 0.2)
        .to(cut, { opacity: 0, duration: 0.3 }, starts.body + 0.4)
        .to(front.querySelector(".dims"), { opacity: 0, duration: 0.3 }, starts.body);
    },

    // GRASP: the car arrives as event-camera dots, then a hand passes over it.
    events({ tl, car, mover, front, starts }) {
      const dots = svgEl("g", { class: "events" });
      mover.appendChild(dots);
      const src = [car.querySelector(".shell"), ...car.querySelectorAll(".tire"), ...car.querySelectorAll(".body path:not(.shell)")];
      const pts = [];
      src.forEach((el) => {
        const len = el.getTotalLength();
        const n = Math.max(6, Math.round(len / 18));
        for (let i = 0; i < n; i++) pts.push(el.getPointAtLength((i / n) * len));
      });
      pts.forEach((p, i) => {
        svgEl("circle", { cx: p.x.toFixed(1), cy: p.y.toFixed(1), r: 3.2, fill: i % 3 ? "#ff6a5c" : "#6fc3ff", stroke: "none" }, dots);
      });
      for (let i = 0; i < 6; i++) {
        svgEl("line", { class: "faint", x1: 30 + i * 14, x2: 140 + i * 6, y1: 180 + i * 24, y2: 180 + i * 24, stroke: "#8fb3d6", "stroke-width": 1.4 }, mover);
      }
      // The hand: an occluder sweeping down in front of the car
      front.innerHTML = `<g class="hand" opacity="0">
          <path d="M430,-40 L430,90 Q430,150 500,160 L600,160 Q660,150 660,90 L660,-10
            M470,90 L470,-120 Q470,-140 490,-140 Q510,-140 510,-120 L510,60
            M510,40 L510,-150 Q510,-170 530,-170 Q550,-170 550,-150 L550,50
            M550,40 L550,-140 Q550,-160 570,-160 Q590,-160 590,-140 L590,60
            M590,60 L590,-100 Q590,-120 610,-120 Q630,-120 630,-100 L630,80
            M430,30 L380,-30 Q365,-50 350,-38 Q338,-26 352,-6 L430,96" stroke="#eaf2fb" stroke-width="2.2" fill="#133a63" fill-opacity="0.9"/>
          <text class="note-text" x="690" y="40">Occluded, still tracked</text>
        </g>`;
      const shapes = car.querySelectorAll(SHAPES);
      gsap.set(shapes, { opacity: 0 });
      tl.from(dots.children, {
        x: () => gsap.utils.random(-420, 420),
        y: () => gsap.utils.random(-260, 140),
        opacity: 0, duration: 1.8, ease: "power3.out", stagger: { amount: 0.3, from: "random" },
      }, 0)
        .to(shapes, { opacity: 1, duration: 0.6 }, 1.9)
        .to(dots, { opacity: 0, duration: 0.6 }, 2.4)
        .to(mover.querySelectorAll(":scope > line"), { opacity: 0, duration: 0.4 }, 1.8);
      const hand = front.querySelector(".hand");
      tl.fromTo(hand, { y: -160, opacity: 0 }, { y: 0, opacity: 1, duration: 0.7 }, 1.9)
        .to(hand, { y: -200, opacity: 0, duration: 0.6 }, starts.body - 0.2);
    },

    // WPI: a multi-pinhole view (overlapping copies) resolves into one image,
    // while a drone threads through obstacles above.
    pinhole({ tl, mover, car, front, starts }) {
      const ghosts = [[-70, -18], [64, 12], [10, -40]].map(([dx, dy]) => {
        const u = svgEl("use", { href: `#${car.id}`, opacity: 0.32 });
        mover.insertBefore(u, car);
        return { u, dx, dy };
      });
      front.innerHTML = `
        <g class="poles">
          <line class="dim" x1="300" y1="-170" x2="300" y2="-40"/>
          <line class="dim" x1="520" y1="-170" x2="520" y2="10"/>
          <line class="dim" x1="740" y1="-170" x2="740" y2="-60"/>
        </g>
        <g class="drone" stroke="#eaf2fb" stroke-width="2.2" fill="#133a63">
          <rect x="-24" y="-8" width="48" height="16" rx="5"/>
          <line x1="-24" y1="-2" x2="-46" y2="-12"/><line x1="24" y1="-2" x2="46" y2="-12"/>
          <ellipse cx="-46" cy="-16" rx="22" ry="4"/><ellipse cx="46" cy="-16" rx="22" ry="4"/>
          <circle cx="0" cy="12" r="5" fill="#ff6a5c" stroke="none"/>
        </g>
        <text class="note-text" x="40" y="-130" opacity="0">Depth through a pinhole mask</text>`;
      const drone = front.querySelector(".drone");
      ghosts.forEach(({ u, dx, dy }) => {
        tl.fromTo(u, { x: dx, y: dy, opacity: 0.32 }, { x: 0, y: 0, opacity: 0, duration: 1.2, ease: "power2.inOut" }, 1.5);
      });
      tl.from(front.querySelector(".poles").children, { drawSVG: "0%", duration: 0.5, stagger: 0.1 }, 0.2)
        .to(front.querySelector(".note-text"), { opacity: 1, duration: 0.3 }, 0.6)
        .fromTo(drone, { opacity: 0 }, { opacity: 1, duration: 0.2 }, 0.3)
        .to(drone, {
          duration: 2.4, ease: "none",
          motionPath: { path: "M-60,-60 C120,-120 200,20 300,10 S420,-130 520,-110 S650,40 740,-10 S900,-120 1080,-80" },
        }, 0.3)
        .to(front.children, { opacity: 0, duration: 0.4 }, starts.body - 0.3);
    },

    // Pingin: riders board the bus, and the dashboard counts users.
    riders({ tl, car, labels, svg, starts }) {
      const body = car.querySelector(".body");
      const heads = [];
      [130, 215, 300, 385, 470, 555, 640].forEach((x, i) => {
        for (let j = 0; j < 2; j++) {
          const cx = x + 20 + j * 30;
          const g = svgEl("g", { class: "rider" }, body);
          svgEl("circle", { cx, cy: 152, r: 9 }, g);
          svgEl("path", { d: `M${cx - 13},188 Q${cx - 12},166 ${cx},166 Q${cx + 12},166 ${cx + 13},188` }, g);
          heads.push(g);
        }
      });
      svgEl("line", { class: "dim", x1: 960, y1: C.GROUND, x2: 960, y2: 170 }, svg.querySelector(".fx-back"));
      const sign = svgEl("g", {}, svg.querySelector(".fx-back"));
      svgEl("rect", { x: 925, y: 130, width: 70, height: 44, rx: 6, fill: "#133a63", stroke: "#eaf2fb", "stroke-width": 2 }, sign);
      const st = svgEl("text", { x: 960, y: 160, "text-anchor": "middle", class: "dim-text", fill: "#eaf2fb" }, sign);
      st.textContent = "Stop";
      const count = svgEl("text", { class: "note-text", "text-anchor": "middle", opacity: 0 }, labels);
      const dashLabel = labels.querySelector('[data-label="dash"]');
      count.setAttribute("x", dashLabel.getAttribute("x"));
      count.setAttribute("y", +dashLabel.getAttribute("y") - 30);
      const n = { v: 0 };
      tl.from(heads, { opacity: 0, y: 14, duration: 0.25, stagger: 0.06 }, 2.0)
        .to(count, { opacity: 1, duration: 0.2 }, starts.dash)
        .to(n, {
          v: 1000, duration: 0.6, ease: "power1.out",
          onUpdate: () => { count.textContent = `${Math.round(n.v).toLocaleString()}${n.v > 999 ? "+" : ""} riders`; },
        }, starts.dash)
        .to(count, { opacity: 0, duration: 0.3 }, starts.dash + 2.6);
    },

    // SedLev: the truck parks over a drain and a laser reads the sediment.
    drain({ tl, svg, starts }) {
      const back = svg.querySelector(".fx-back");
      back.innerHTML = `
        <rect x="380" y="338" width="150" height="80" fill="#0f2f52" stroke="#8fb3d6" stroke-width="1.6"/>
        <rect class="sediment" x="381" y="417" width="148" height="0" fill="#ffc857" fill-opacity="0.35"/>
        <path d="M380,330 L530,330" stroke="#eaf2fb" stroke-width="5" stroke-dasharray="8 6"/>`;
      const front = svg.querySelector(".fx-front");
      front.innerHTML = `
        <rect x="438" y="296" width="34" height="14" rx="3" fill="#133a63" stroke="#ff6a5c" stroke-width="2"/>
        <line class="laser" x1="455" y1="310" x2="455" y2="380" stroke="#ff6a5c" stroke-width="2" stroke-dasharray="6 5"/>
        <text class="note-text readout" x="548" y="400">Sediment 0%</text>`;
      const sed = back.querySelector(".sediment");
      const laser = front.querySelector(".laser");
      const readout = front.querySelector(".readout");
      const lvl = { v: 0 };
      gsap.set(front.children, { opacity: 0 });
      tl.from(back.children, { opacity: 0, duration: 0.4 }, 0.4)
        .to(front.children, { opacity: 1, duration: 0.3 }, 2.1)
        .from(laser, { drawSVG: "0%", duration: 0.4 }, 2.1)
        .to(sed, { attr: { y: 380, height: 37 }, duration: 1.2, ease: "power1.inOut" }, 2.3)
        .to(lvl, {
          v: 46, duration: 1.2, ease: "power1.inOut",
          onUpdate: () => { readout.textContent = `Sediment ${Math.round(lvl.v)}%`; },
        }, 2.3)
        .to(front.children, { opacity: 0, duration: 0.4 }, starts.reassemble);
    },
  };

  /* ---------- Lineup sheets ---------- */
  const ORDER = ["body", "engine", "chassis", "dash", "wheels", "plate"];
  const NAMES = { body: "Body", engine: "Engine", chassis: "Chassis", dash: "Dashboard", wheels: "Wheels", plate: "Plate" };

  document.querySelectorAll(".sheet").forEach((sheet) => {
    const svg = sheet.querySelector(".drawing");
    const type = sheet.dataset.car;
    buildStage(svg, type, sheet.dataset.plate, sheet.id);
    const mover = svg.querySelector(".mover");
    const car = svg.querySelector(".car");
    const labels = svg.querySelector(".labels");
    const ex = C.explodeFor(type);

    const el = {
      body: car.querySelector(".body"),
      engine: car.querySelector(".engine"),
      chassis: car.querySelector(".chassis"),
      dash: car.querySelector(".dash"),
      "wheel-r": car.querySelector(".wheel-r"),
      "wheel-f": car.querySelector(".wheel-f"),
      plate: car.querySelector(".plate"),
    };
    const groups = { body: ["body"], engine: ["engine"], chassis: ["chassis"], dash: ["dash"], wheels: ["wheel-r", "wheel-f"], plate: ["plate"] };

    // Labels sit next to where each part ends up.
    ORDER.forEach((k) => {
      const key = k === "wheels" ? "wheel-f" : k;
      const b = el[key].getBBox();
      const [dx, dy] = ex[key];
      const below = k === "wheels" || k === "chassis";
      const t = svgEl("text", {
        class: "note-text", "data-label": k, "text-anchor": "middle", opacity: 0,
        x: (b.x + b.width / 2 + dx).toFixed(0),
        y: (below ? b.y + b.height + dy + 34 : b.y + dy - 14).toFixed(0),
      }, labels);
      t.textContent = NAMES[k];
    });

    gsap.set(el.plate, { scaleX: 0.1, scaleY: 0.6, transformOrigin: "50% 50%" });

    const tl = gsap.timeline({ paused: true, defaults: { ease: "power2.inOut" } });
    const spins = [...car.querySelectorAll(".spin")];
    const radius = (s) => +s.querySelector(".tire").getAttribute("r");
    const IN = 1300, OUT_DIST = 1500;

    // 1. Drive in while the line work draws itself
    tl.fromTo(mover, { x: -IN }, { x: 0, duration: 2, ease: "power2.out" }, 0);
    spins.forEach((s) => tl.fromTo(s, { rotation: -spinDeg(IN, radius(s)) }, { rotation: 0, transformOrigin: "50% 50%", duration: 2, ease: "power2.out" }, 0));
    if (sheet.dataset.fx !== "events") {
      tl.from(car.querySelectorAll(SHAPES), { drawSVG: "0%", duration: 1.8, stagger: { amount: 0.4 }, ease: "none" }, 0);
    }
    tl.from(car.querySelectorAll(".shell, .tire, .plate rect, text"), { fillOpacity: 0, duration: 0.5 }, 1.7);

    // 2. Tear down, one part at a time
    const starts = {};
    const T0 = 3, STEP = 0.8;
    ORDER.forEach((k, i) => {
      const at = T0 + i * STEP;
      starts[k] = at;
      groups[k].forEach((key) => {
        const [dx, dy] = ex[key];
        const vars = { x: dx, y: dy, duration: 0.65 };
        if (key === "plate") Object.assign(vars, { scaleX: 1, scaleY: 1 });
        tl.to(el[key], vars, at);
      });
      tl.to(labels.querySelector(`[data-label="${k}"]`), { opacity: 1, duration: 0.3 }, at + 0.35);
    });

    // 3. Put it back together and drive off
    const BACK = T0 + ORDER.length * STEP + 1.0;
    starts.reassemble = BACK;
    tl.to(Object.values(el), { x: 0, y: 0, duration: 0.8 }, BACK)
      .to(el.plate, { scaleX: 0.1, scaleY: 0.6, duration: 0.8 }, BACK)
      .to(labels.children, { opacity: 0, duration: 0.3 }, BACK);
    const OUT = BACK + 1.1;
    tl.to(mover, { x: OUT_DIST, duration: 1.6, ease: "power2.in" }, OUT);
    spins.forEach((s) => tl.to(s, { rotation: `+=${spinDeg(OUT_DIST, radius(s))}`, duration: 1.6, ease: "power2.in" }, OUT));

    const fx = FX[sheet.dataset.fx];
    if (fx) fx({ tl, svg, car, mover, labels, starts, front: svg.querySelector(".fx-front"), back: svg.querySelector(".fx-back") });

    // Highlight the part being explained in the spec list
    const items = [...sheet.querySelectorAll(".spec li")];
    const sync = () => {
      const t = tl.time();
      let idx = 0;
      ORDER.forEach((k, i) => { if (t >= starts[k]) idx = i; });
      items.forEach((li) => {
        const i = ORDER.indexOf(li.dataset.part);
        li.classList.toggle("is-seen", i <= idx);
        li.classList.toggle("is-active", i === idx);
      });
    };
    tl.eventCallback("onUpdate", sync);

    if (reduced) {
      tl.time(starts.plate + 0.8); // show the torn-down drawing, no motion
      return;
    }
    sync();
    ScrollTrigger.create({
      trigger: sheet, start: "top top", end: () => `+=${innerHeight * 3.4}`,
      pin: true, scrub: 0.7, animation: tl,
    });
  });

  /* ---------- Garage bays ---------- */
  const mini = (x, y, s, type) => `<g transform="translate(${x} ${y}) scale(${s})">${C.carMarkup(type, "")}</g>`;
  const BAYS = {
    hatch(svg) {
      svg.innerHTML = `<g class="lift">${C.carMarkup("hatch", "SLOT")}</g>
        <text class="note-text slot-note" x="500" y="94" text-anchor="middle">Slot 1: body  Slot 2: wheels  Slot 3: engine</text>`;
    },
    classic(svg) {
      // MapPin: the car as a field of pins that rise into a relief on hover
      const t = C.TYPES.classic;
      const p = new Path2D(t.body);
      const ctx = document.createElement("canvas").getContext("2d");
      const wheels = t.wheels;
      let s = "";
      for (let y = 112; y <= 330; y += 13) {
        for (let x = 222; x <= 780; x += 13) {
          const inBody = ctx.isPointInPath(p, x, y);
          const inWheel = wheels.some(([cx, cy, r]) => (x - cx) ** 2 + (y - cy) ** 2 <= r * r);
          if (!inBody && !inWheel) continue;
          const h = -Math.round(6 + 34 * Math.max(0, 1 - Math.abs(x - 500) / 300) * (1 - (y - 112) / 260));
          s += `<circle class="pin" cx="${x}" cy="${y}" r="3.4" style="--h:${h}px"/>`;
        }
      }
      svg.innerHTML = `<g>${s}</g>`;
    },
    convoy(svg) {
      svg.innerHTML = `
        <path class="mesh-link" d="M330,250 L500,230 L670,250 M330,250 Q500,150 670,250"/>
        ${mini(150, 190, 0.38, "hatch")}${mini(320, 170, 0.38, "pod")}${mini(490, 190, 0.38, "hatch")}
        <path class="cover" d="M190,322 Q200,180 330,170 Q500,150 670,170 Q800,180 810,322 Z"/>
        <text class="note-text cover-text" x="500" y="250" text-anchor="middle">Parked</text>`;
    },
    pod(svg) {
      svg.innerHTML = `<defs><linearGradient id="bay-beam" x1="0" x2="1"><stop offset="0" stop-color="#ffc857" stop-opacity=".5"/><stop offset="1" stop-color="#ffc857" stop-opacity="0"/></linearGradient></defs>
        <path class="beam" d="M770,216 L860,170 L860,280 Z"/>
        <g class="lift">${C.carMarkup("pod", "AGENT")}</g>`;
    },
    kart(svg) {
      svg.innerHTML = `<g class="lift">${C.carMarkup("kart", "")}</g>`;
    },
    quads(svg) {
      const quad = (x, y) => `<g class="quad" transform="translate(${x} ${y})">
          <rect x="-26" y="-9" width="52" height="18" rx="6" fill="#133a63" stroke="#eaf2fb" stroke-width="2"/>
          <line x1="-26" y1="-3" x2="-52" y2="-14" class="rotor"/><line x1="26" y1="-3" x2="52" y2="-14" class="rotor"/>
          <ellipse class="rotor" cx="-52" cy="-18" rx="26" ry="5"/><ellipse class="rotor" cx="52" cy="-18" rx="26" ry="5"/>
          <circle cx="0" cy="13" r="5" fill="#ff6a5c"/>
        </g>`;
      svg.innerHTML = `<path class="mesh-link" d="M260,250 Q400,120 520,190 T760,150" fill="none"/>
        <g class="fleet">${quad(260, 250)}${quad(420, 160)}${quad(600, 200)}${quad(760, 150)}</g>`;
    },
  };
  document.querySelectorAll(".bay").forEach((bay) => {
    const build = BAYS[bay.dataset.car];
    const svg = bay.querySelector(".bay-svg");
    if (build) build(svg);
    // On touch screens a tap toggles the lift
    bay.addEventListener("click", (e) => {
      if (e.target.closest("a")) return;
      bay.classList.toggle("is-lifted");
    });
  });

  /* ---------- The route ---------- */
  const map = document.querySelector(".route-map");
  const road = map.querySelector(".road");
  let routeTrigger;
  function buildRoute() {
    if (routeTrigger) routeTrigger.kill();
    const narrow = innerWidth <= 860;
    const left = narrow ? 14 : 30, right = narrow ? 44 : 90;
    const stops = [...map.querySelectorAll(".stops li")];
    const top = map.getBoundingClientRect().top;
    const ys = stops.map((li) => li.getBoundingClientRect().top - top + 14);
    const H = map.offsetHeight;
    let d = `M${(left + right) / 2},0`;
    let px = (left + right) / 2, py = 0;
    const xs = [];
    ys.forEach((y, i) => {
      const x = i % 2 ? left : right;
      const my = (py + y) / 2;
      d += ` C${px},${my} ${x},${my} ${x},${y}`;
      xs.push(x);
      px = x; py = y;
    });
    d += ` C${px},${py + 60} ${px},${H - 20} ${px},${H}`;
    road.setAttribute("viewBox", `0 0 ${narrow ? 60 : 120} ${H}`);
    road.style.height = `${H}px`;
    road.innerHTML = `
      <path class="lane" d="${d}"/>
      <path class="lane-dash" d="${d}"/>
      ${ys.map((y, i) => `<circle class="stop-dot" cx="${xs[i]}" cy="${y}" r="8"/>`).join("")}
      <g class="runner"><rect x="-11" y="-19" width="22" height="38" rx="7"/><line class="light" x1="-6" y1="19" x2="-6" y2="22"/><line class="light" x1="6" y1="19" x2="6" y2="22"/><rect x="-7" y="-6" width="14" height="12" rx="3" fill="none"/></g>`;
    road.setAttribute("preserveAspectRatio", "none");
    road.style.width = `${narrow ? 60 : 120}px`;
    if (reduced) return;
    const lane = road.querySelector(".lane");
    const tl = gsap.timeline({ defaults: { ease: "none" } })
      .from(lane, { drawSVG: "0%" }, 0)
      .to(road.querySelector(".runner"), { motionPath: { path: lane, align: lane, alignOrigin: [0.5, 0.5], autoRotate: -90 } }, 0);
    routeTrigger = ScrollTrigger.create({ trigger: map, start: "top 70%", end: "bottom 70%", scrub: 0.5, animation: tl });
  }
  buildRoute();
  let rt;
  addEventListener("resize", () => {
    clearTimeout(rt);
    rt = setTimeout(() => { buildRoute(); ScrollTrigger.refresh(); }, 200);
  });
  document.fonts && document.fonts.ready.then(() => { buildRoute(); ScrollTrigger.refresh(); });
})();
