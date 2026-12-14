/* Car geometry for the blueprint drawings.
 *
 * Every car is drawn side-on, facing right, in a 1000-wide coordinate space
 * with the road at y = 330. Each car is split into the same six parts, so
 * every project can be "torn down" the same way:
 *   body    -> the story        engine -> core tech
 *   chassis -> architecture     dash   -> results
 *   wheels  -> real-world impact plate -> name and links
 */
(function () {
  const GROUND = 330;

  const wheel = (cx, cy, r, cls) => {
    const spokes = [0, 72, 144, 216, 288]
      .map((a) => {
        const t = (a * Math.PI) / 180;
        const x = cx + Math.cos(t) * r * 0.55;
        const y = cy + Math.sin(t) * r * 0.55;
        return `<line x1="${cx}" y1="${cy}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}"/>`;
      })
      .join("");
    return `<g class="part wheel ${cls}" data-part="wheels">
      <g class="spin">
        <circle class="tire" cx="${cx}" cy="${cy}" r="${r}"/>
        <circle cx="${cx}" cy="${cy}" r="${(r * 0.62).toFixed(1)}"/>
        <circle cx="${cx}" cy="${cy}" r="${(r * 0.12).toFixed(1)}"/>
        ${spokes}
      </g>
    </g>`;
  };

  const engine = (x, y, w, h) => {
    const cyl = [0.2, 0.4, 0.6, 0.8]
      .map((f) => `<line x1="${x + w * f}" y1="${y}" x2="${x + w * f}" y2="${y + h * 0.55}"/>`)
      .join("");
    return `<g class="part engine" data-part="engine">
      <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="4"/>
      <rect x="${x + w * 0.1}" y="${y - h * 0.28}" width="${w * 0.8}" height="${h * 0.28}" rx="3"/>
      ${cyl}
      <circle cx="${x + w * 0.85}" cy="${y + h * 0.75}" r="${h * 0.14}"/>
    </g>`;
  };

  const dash = (x, y) => `<g class="part dash" data-part="dash">
      <path d="M${x - 34},${y + 14} A34,34 0 0 1 ${x + 34},${y + 14}"/>
      <path d="M${x - 22},${y + 14} A22,22 0 0 1 ${x + 22},${y + 14}"/>
      <line class="needle" x1="${x}" y1="${y + 14}" x2="${x + 18}" y2="${y - 6}"/>
      <rect x="${x - 44}" y="${y + 14}" width="88" height="14" rx="3"/>
    </g>`;

  // The plate is drawn full size and squashed onto the bumper; the teardown
  // turns it to face the viewer so its text becomes readable.
  const plate = (x, y, text) => `<g class="part plate" data-part="plate" data-x="${x}" data-y="${y}">
      <rect x="${x - 50}" y="${y - 20}" width="100" height="40" rx="5"/>
      <text x="${x}" y="${y + 8}" text-anchor="middle">${text}</text>
    </g>`;

  const chassis = (x1, x2, y, springs) => {
    const zig = springs
      .map((sx) => {
        let d = `M${sx - 10},${y - 2}`;
        for (let i = 0; i < 5; i++) d += ` L${sx + (i % 2 ? -10 : 10)},${y - 8 - i * 8}`;
        return `<path d="${d}"/>`;
      })
      .join("");
    return `<g class="part chassis" data-part="chassis">
      <rect x="${x1}" y="${y}" width="${x2 - x1}" height="10" rx="3"/>
      <line x1="${x1 + 20}" y1="${y + 5}" x2="${x2 - 20}" y2="${y + 5}" class="faint"/>
      ${zig}
    </g>`;
  };

  /* Car types. `body` is the outer shell; `detail` is drawn on top of it
     (windows, lights, trim) and moves with it. */
  const TYPES = {
    coupe: {
      body: "M175,300 L178,245 Q185,226 235,219 L335,210 Q385,152 470,146 L565,146 Q625,150 668,203 L795,216 Q828,222 830,252 L828,300 Z",
      detail: `<path d="M352,206 Q396,162 470,157 L505,157 L505,206 Z"/>
        <path d="M517,157 L560,157 Q610,162 645,205 L517,206 Z"/>
        <path class="light front" d="M800,229 L825,236 L824,247 L800,244 Z"/>
        <rect class="light rear" x="180" y="234" width="10" height="14" rx="2"/>
        <line x1="512" y1="210" x2="512" y2="292" class="faint"/>`,
      wheels: [[300, 288, 42], [702, 288, 42]],
      engine: [660, 238, 118, 48],
      dash: [585, 196],
      plate: [176, 268],
      chassis: [200, 800, 290],
    },
    supercar: {
      body: "M160,306 L163,264 Q168,246 210,240 L360,228 Q430,168 522,160 L585,162 Q642,172 702,222 L822,240 Q852,248 854,274 L852,306 Z",
      detail: `<path d="M392,226 Q447,180 522,171 L580,173 Q626,183 670,224 Z"/>
        <line x1="528" y1="172" x2="528" y2="226" class="faint"/>
        <path d="M178,240 L160,214 L250,214 L240,240"/>
        <path class="light front" d="M815,246 L846,252 L846,262 L818,258 Z"/>
        <rect class="light rear" x="164" y="254" width="12" height="10" rx="2"/>
        <path d="M600,262 L680,262" class="faint"/>`,
      wheels: [[290, 292, 38], [726, 292, 40]],
      engine: [228, 252, 112, 40],
      dash: [612, 212],
      plate: [162, 280],
      chassis: [200, 810, 294],
    },
    rally: {
      body: "M190,300 L192,190 Q196,170 225,166 L292,160 Q332,112 402,104 L560,104 Q602,106 640,160 L780,180 Q812,186 813,215 L813,300 Z",
      detail: `<path d="M304,158 Q338,120 398,113 L470,113 L470,158 Z"/>
        <path d="M482,113 L555,113 Q590,117 624,158 L482,158 Z"/>
        <line x1="330" y1="96" x2="575" y2="96"/>
        <line x1="350" y1="96" x2="350" y2="104"/><line x1="555" y1="96" x2="555" y2="104"/>
        <rect class="light front" x="520" y="84" width="60" height="10" rx="3"/>
        <path class="light front" d="M790,192 L812,198 L812,210 L790,206 Z"/>
        <circle cx="476" cy="222" r="30"/>
        <text x="476" y="234" text-anchor="middle" class="decal">3</text>
        <rect class="light rear" x="195" y="190" width="10" height="20" rx="2"/>`,
      wheels: [[302, 282, 48], [690, 282, 48]],
      engine: [662, 196, 120, 54],
      dash: [585, 148],
      plate: [191, 252],
      chassis: [210, 795, 286],
    },
    bus: {
      body: "M90,305 L90,120 Q92,100 115,98 L860,98 Q902,100 906,142 L910,305 Z",
      detail: [130, 215, 300, 385, 470, 555, 640]
        .map((x) => `<rect class="win" x="${x}" y="122" width="70" height="66" rx="6"/>`)
        .join("") +
        `<path d="M820,112 L884,112 Q894,114 895,150 L895,196 L820,196 Z"/>
        <rect x="738" y="118" width="58" height="176" rx="4"/>
        <line x1="767" y1="118" x2="767" y2="294" class="faint"/>
        <line x1="90" y1="214" x2="730" y2="214"/>
        <line x1="90" y1="226" x2="730" y2="226" class="faint"/>
        <path class="light front" d="M890,230 L908,232 L908,250 L890,248 Z"/>
        <rect class="light rear" x="94" y="232" width="10" height="22" rx="2"/>`,
      wheels: [[250, 288, 42], [808, 288, 42]],
      engine: [118, 236, 112, 50],
      dash: [858, 186],
      plate: [92, 270],
      chassis: [120, 880, 292],
    },
    truck: {
      body: "M120,300 L120,170 L560,170 L560,112 Q564,98 580,98 L700,98 Q736,100 770,160 L842,172 Q870,178 872,206 L872,300 Z",
      detail: `<path d="M586,110 L690,110 Q722,112 746,160 L586,160 Z"/>
        <rect x="150" y="186" width="120" height="50" rx="4"/>
        <rect x="290" y="186" width="120" height="50" rx="4"/>
        <line x1="120" y1="252" x2="560" y2="252" class="faint"/>
        <rect class="light beacon" x="610" y="86" width="40" height="12" rx="3"/>
        <path class="light front" d="M850,184 L872,190 L872,204 L850,200 Z"/>
        <rect class="light rear" x="124" y="200" width="10" height="22" rx="2"/>`,
      wheels: [[262, 285, 45], [722, 285, 45]],
      engine: [742, 208, 112, 56],
      dash: [700, 148],
      plate: [122, 266],
      chassis: [140, 860, 290],
    },
    hatch: {
      body: "M250,305 L252,205 Q256,185 280,180 L330,176 Q370,130 440,124 L540,124 Q590,128 625,180 L720,196 Q748,202 750,230 L750,305 Z",
      detail: `<path d="M345,174 Q378,138 438,134 L480,134 L480,174 Z"/>
        <path d="M492,134 L538,134 Q575,138 605,176 L492,176 Z"/>
        <path class="light front" d="M728,208 L750,214 L750,226 L728,222 Z"/>
        <rect class="light rear" x="255" y="206" width="9" height="18" rx="2"/>`,
      wheels: [[338, 292, 38], [650, 292, 38]],
      engine: [628, 222, 100, 44],
      dash: [565, 170],
      plate: [252, 262],
      chassis: [270, 730, 294],
    },
    classic: {
      body: "M230,305 L232,240 Q240,200 300,186 Q362,120 470,115 Q600,112 652,176 Q702,190 742,214 Q772,234 774,270 L772,305 Z",
      detail: `<path d="M330,182 Q380,132 455,127 L455,182 Z"/>
        <path d="M468,127 Q560,126 610,180 L468,182 Z"/>`,
      wheels: [[322, 292, 38], [680, 292, 38]],
      engine: [600, 222, 110, 44],
      dash: [560, 176],
      plate: [232, 262],
      chassis: [250, 760, 294],
    },
    pod: {
      body: "M230,305 L232,170 Q236,120 300,115 L700,115 Q760,120 768,175 L770,305 Z",
      detail: `<path d="M270,132 L730,132 Q746,134 748,170 L748,190 L252,190 L252,170 Q254,134 270,132 Z"/>
        <rect x="470" y="98" width="60" height="17" rx="5"/>
        <circle cx="500" cy="92" r="8"/>
        <path class="light front" d="M752,206 L770,208 L770,228 L752,226 Z"/>`,
      wheels: [[322, 290, 40], [680, 290, 40]],
      engine: [270, 224, 100, 44],
      dash: [650, 186],
      plate: [232, 262],
      chassis: [250, 750, 294],
    },
    roadster: {
      body: "M200,305 L204,252 Q212,234 258,229 L420,222 L452,186 L466,186 L458,222 L652,226 Q758,232 800,250 Q816,262 816,282 L813,305 Z",
      detail: `<path d="M372,222 Q376,194 398,192 Q414,194 416,222"/>
        <line x1="470" y1="232" x2="470" y2="296" class="faint"/>
        <path d="M560,240 L640,240" class="faint"/>
        <path class="light front" d="M792,248 L815,256 L815,268 L792,262 Z"/>
        <rect class="light rear" x="204" y="246" width="10" height="14" rx="2"/>`,
      wheels: [[305, 290, 40], [705, 290, 40]],
      engine: [610, 244, 110, 40],
      dash: [520, 214],
      plate: [202, 272],
      chassis: [220, 790, 294],
    },
    kart: {
      body: "M380,300 L380,252 Q382,226 410,222 L432,222 L444,300 Z",
      detail: `<line x1="262" y1="300" x2="742" y2="300"/>
        <path d="M612,300 L742,290 L742,270 L640,266 Z"/>
        <line x1="560" y1="292" x2="602" y2="238"/>
        <ellipse cx="606" cy="232" rx="6" ry="18"/>`,
      wheels: [[330, 300, 30], [660, 300, 30]],
      engine: [292, 262, 64, 34],
      dash: [606, 212],
      plate: [264, 288],
      chassis: [280, 720, 304],
    },
  };

  /** Build the SVG markup for a car. */
  function carMarkup(type, plateText) {
    const t = TYPES[type];
    const [cx1, cx2, cy] = t.chassis;
    return `<g class="car car-${type}">
      ${chassis(cx1, cx2, cy, t.wheels.map((w) => w[0]))}
      ${engine(...t.engine)}
      ${dash(...t.dash)}
      <g class="part body" data-part="body">
        <path class="shell" d="${t.body}"/>
        ${t.detail}
      </g>
      ${plate(t.plate[0], t.plate[1], plateText || "")}
      ${wheel(...t.wheels[0], "wheel-r")}
      ${wheel(...t.wheels[1], "wheel-f")}
    </g>`;
  }

  /* Where each part goes in the teardown, per car type ([dx, dy]). */
  const EXPLODE_DEFAULT = {
    body: [0, -165],
    engine: [150, -12],
    dash: [-130, -6],
    chassis: [0, 0],
    "wheel-r": [-110, 28],
    "wheel-f": [110, 28],
    plate: [-70, -150],
  };
  const EXPLODE = {
    supercar: { engine: [-10, -10], dash: [70, -40], plate: [-60, -110] },
    rally: { body: [0, -190], engine: [150, 40], dash: [-180, 10] },
    bus: { body: [0, -190], engine: [-20, 4], dash: [-260, 30], "wheel-r": [-70, 28], "wheel-f": [60, 28], plate: [10, -120] },
    truck: { body: [0, -190], engine: [60, 30], dash: [-330, 10], plate: [-30, -130] },
  };
  const explodeFor = (type) => Object.assign({}, EXPLODE_DEFAULT, EXPLODE[type] || {});

  window.CARS = { GROUND, TYPES, carMarkup, explodeFor, wheel };
})();
