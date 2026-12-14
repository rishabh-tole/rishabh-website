/* The drive.
 *
 * A real 911 Turbo S on a real alpine pass (a ground-projected 360° photo).
 * Scroll drives one GSAP timeline that writes to a plain state object `S`;
 * the render loop reads S every frame and damps toward it, so the camera
 * glides and every move plays backward when you scroll up.
 */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import { GroundedSkybox } from "three/addons/objects/GroundedSkybox.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { Pass, FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

const root = document.documentElement;

/* ---------- Valet mode, available everywhere ---------- */
const valetBtn = document.querySelector(".valet-toggle");
const isValet = root.classList.contains("valet");
valetBtn.setAttribute("aria-pressed", String(isValet));
valetBtn.addEventListener("click", () => {
  try { localStorage.setItem("valet", isValet ? "off" : "on"); } catch {}
  location.reload();
});

const canWebGL = (() => {
  try { return !!document.createElement("canvas").getContext("webgl2"); } catch { return false; }
})();
if (!isValet && !canWebGL) {
  root.classList.add("valet");
} else if (!isValet) {
  start().catch((err) => {
    console.error(err);
    root.classList.add("valet");
  });
}

async function start() {
  const MOBILE = matchMedia("(max-width: 760px)").matches || navigator.hardwareConcurrency <= 4;
  const BG_LAYER = 1;

  /* ---------- Renderer, scene, camera ---------- */
  const canvas = document.getElementById("scene");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(devicePixelRatio, MOBILE ? 1.25 : 1.75));
  renderer.setSize(innerWidth, innerHeight);
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.localClippingEnabled = true;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, innerWidth / innerHeight, 0.1, 400);
  camera.position.set(3.6, 0.85, 7.2);
  camera.lookAt(-1.1, 0.65, 0.85);

  /* ---------- Loading ---------- */
  const bar = document.querySelector(".loader-bar span");
  const progress = { glb: 0, hdr: 0, jpg: 0 };
  const showProgress = () => { bar.style.width = `${Math.round(((progress.glb + progress.hdr + progress.jpg) / 3) * 100)}%`; };
  const onProg = (k) => (e) => { if (e.total) { progress[k] = e.loaded / e.total; showProgress(); } };

  const gltfLoader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const [gltf, hdr, backdrop] = await Promise.all([
    gltfLoader.loadAsync("assets/cars/911-turbo-s.glb", onProg("glb")),
    new HDRLoader().loadAsync("assets/env/orbita_1k.hdr", onProg("hdr")),
    new THREE.TextureLoader().loadAsync(MOBILE ? "assets/env/orbita_3k.jpg" : "assets/env/orbita_6k.jpg", onProg("jpg")),
  ]);

  /* ---------- The mountain pass ---------- */
  // Rotates the photo so the road runs along the car (+z is forward).
  const Q = new URLSearchParams(location.search);
  const ENV_YAW = Q.has("yaw") ? +Q.get("yaw") : -1.27;
  const ENV_HEIGHT = Q.has("h") ? +Q.get("h") : 1.4;
  const ENV_RADIUS = 140;

  hdr.mapping = THREE.EquirectangularReflectionMapping;
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromEquirectangular(hdr).texture;
  scene.environmentRotation.y = ENV_YAW;
  hdr.dispose();
  pmrem.dispose();

  backdrop.colorSpace = THREE.SRGBColorSpace;
  backdrop.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const sky = new GroundedSkybox(backdrop, ENV_HEIGHT, ENV_RADIUS, MOBILE ? 96 : 160);
  const LANE = Q.has("lane") ? +Q.get("lane") : 0.7; // nudges the car to the middle of the road
  sky.position.set(LANE, ENV_HEIGHT - 0.01, 0);
  sky.rotation.y = ENV_YAW;
  sky.layers.set(BG_LAYER);
  scene.add(sky);

  // A copy of only the flat road disc. It slides under the car while the
  // mountains (on the static dome) stay put, which is what driving looks like.
  const groundGeo = (() => {
    const g = sky.geometry.clone();
    const pos = g.getAttribute("position");
    const idx = g.getIndex().array;
    const keep = [];
    const flat = (i) => pos.getY(i) <= -ENV_HEIGHT + 1e-3;
    for (let i = 0; i < idx.length; i += 3) {
      if (flat(idx[i]) && flat(idx[i + 1]) && flat(idx[i + 2])) keep.push(idx[i], idx[i + 1], idx[i + 2]);
    }
    g.setIndex(keep);
    return g;
  })();
  const ground = new THREE.Mesh(groundGeo, sky.material);
  ground.position.copy(sky.position);
  ground.rotation.copy(sky.rotation);
  ground.renderOrder = 1;
  ground.layers.set(BG_LAYER);
  scene.add(ground);

  /* ---------- The car ---------- */
  const SCALE = 1.42; // the model is ~3.2 units long; a 992 is 4.54 m
  const car = new THREE.Group();
  scene.add(car);
  const model = gltf.scene;
  model.scale.setScalar(SCALE);
  car.add(model);
  model.updateMatrixWorld(true);

  const MAT = {
    paint: new THREE.MeshPhysicalMaterial({ name: "paint", color: 0xa3121a, roughness: 0.3, metalness: 0.08, clearcoat: 1, clearcoatRoughness: 0.035, envMapIntensity: 1.15 }),
    glass: new THREE.MeshPhysicalMaterial({ name: "glass", color: 0x0b0e10, roughness: 0.02, metalness: 0.1, envMapIntensity: 1.6 }),
    chrome: new THREE.MeshStandardMaterial({ name: "chrome", color: 0xe8e8e8, roughness: 0.1, metalness: 1 }),
    trim: new THREE.MeshStandardMaterial({ name: "trim", color: 0x18191b, roughness: 0.45, metalness: 0.3 }),
    plastic: new THREE.MeshStandardMaterial({ name: "plastic", color: 0x111213, roughness: 0.62, metalness: 0.05 }),
    tyre: new THREE.MeshStandardMaterial({ name: "tyre", color: 0x1a1a1a, roughness: 0.88, metalness: 0 }),
    wheel_rim: new THREE.MeshStandardMaterial({ name: "wheel_rim", color: 0xa4a7ab, roughness: 0.26, metalness: 1 }),
    brake_disc: new THREE.MeshStandardMaterial({ name: "brake_disc", color: 0x6c6c6c, roughness: 0.42, metalness: 1 }),
    caliper: new THREE.MeshPhysicalMaterial({ name: "caliper", color: 0xe7bd14, roughness: 0.32, metalness: 0.15, clearcoat: 0.7 }),
    headlight: new THREE.MeshStandardMaterial({ name: "headlight", color: 0xe9eef2, roughness: 0.12, metalness: 0.2, emissive: 0xf4f7ff, emissiveIntensity: 0.25 }),
    taillight: new THREE.MeshStandardMaterial({ name: "taillight", color: 0x6d090d, roughness: 0.2, metalness: 0.1, emissive: 0xff2018, emissiveIntensity: 0.5 }),
    badge: new THREE.MeshStandardMaterial({ name: "badge", color: 0xc9a54a, roughness: 0.3, metalness: 1 }),
    plate: new THREE.MeshStandardMaterial({ name: "plate", color: 0xf4f4f0, roughness: 0.5 }),
  };
  model.traverse((o) => {
    if (!o.isMesh) return;
    // The source mesh is flat-shaded; smooth it except across real creases.
    o.geometry = toCreasedNormals(o.geometry, Math.PI / 5);
    if (MAT[o.material.name]) o.material = MAT[o.material.name];
  });

  const find = (prefix) => {
    let hit = null;
    car.traverse((o) => { if (!hit && o.name.startsWith(prefix)) hit = o; });
    return hit;
  };
  // Move parts out from under the body so each can be pulled off on its own.
  const detach = (prefix) => { const o = find(prefix); car.attach(o); return o; };
  const body = detach("Body");
  const wheelGroups = ["FL_", "FR_", "RL_", "RR_"].map(detach);
  const headlights = detach("headlights");
  const taillights = detach("tailights");
  const spoiler = detach("spoiler");
  const intercooler = detach("intercooler");
  const plateRear = detach("plate_");

  // Spin pivots at each wheel's true centre, rotating about the car's x axis
  const box = new THREE.Box3();
  const wheels = wheelGroups.map((g) => {
    const tyre = g.children.find((c) => c.name.startsWith("wheel")) || g;
    box.setFromObject(tyre);
    const centre = box.getCenter(new THREE.Vector3());
    const radius = box.getSize(new THREE.Vector3()).y / 2;
    const pivot = new THREE.Group();
    g.add(pivot);
    pivot.position.copy(g.worldToLocal(centre.clone()));
    pivot.updateMatrixWorld(true);
    pivot.attach(tyre);
    const q = new THREE.Quaternion();
    pivot.getWorldQuaternion(q);
    const axis = new THREE.Vector3(1, 0, 0).applyQuaternion(q.invert()).normalize();
    const side = Math.sign(centre.x) || 1;
    // Local offset that pushes the tyre outward (revealing the brake)
    const outLocal = g.worldToLocal(centre.clone().add(new THREE.Vector3(side * 0.38, 0, 0))).sub(g.worldToLocal(centre.clone()));
    return { group: g, pivot, tyre, axis, side, centre, radius, tyreBase: tyre.position.clone(), outLocal };
  });

  // Motion-blurred rim discs, faded in at speed so wheels don't strobe
  const rimTex = (() => {
    const c = document.createElement("canvas"); c.width = c.height = 256;
    const x = c.getContext("2d");
    const g = x.createRadialGradient(128, 128, 8, 128, 128, 128);
    g.addColorStop(0, "#3a3b3d"); g.addColorStop(0.18, "#cfd2d6"); g.addColorStop(0.26, "#6e7175");
    g.addColorStop(0.62, "#8d9094"); g.addColorStop(0.8, "#c3c6ca"); g.addColorStop(0.9, "#4a4c4f"); g.addColorStop(1, "rgba(30,30,30,0)");
    x.fillStyle = g; x.beginPath(); x.arc(128, 128, 128, 0, Math.PI * 2); x.fill();
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
  })();
  wheels.forEach((w) => {
    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(w.radius * 0.74, 48),
      new THREE.MeshStandardMaterial({ map: rimTex, metalness: 0.9, roughness: 0.35, transparent: true, opacity: 0, depthWrite: false })
    );
    disc.rotation.y = w.side * Math.PI / 2;
    const p = w.group.worldToLocal(w.centre.clone().add(new THREE.Vector3(w.side * 0.13, 0, 0)));
    disc.position.copy(p);
    w.group.add(disc);
    w.blur = disc;
  });

  // Licence plate with readable text
  function makePlate(text) {
    const c = document.createElement("canvas"); c.width = 1040; c.height = 224;
    const x = c.getContext("2d");
    x.fillStyle = "#f5f4ef"; x.fillRect(0, 0, 1040, 224);
    x.strokeStyle = "#111"; x.lineWidth = 14; x.strokeRect(10, 10, 1020, 204);
    x.fillStyle = "#111"; x.font = "700 150px Archivo, Arial, sans-serif"; x.textAlign = "center"; x.textBaseline = "middle";
    x.fillText(text, 520, 120);
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
  }
  const plateTex = makePlate("SW FD04");
  box.setFromObject(plateRear);
  const plateCentre = box.getCenter(new THREE.Vector3());
  const plateSize = box.getSize(new THREE.Vector3());
  plateRear.visible = false;
  const plate = new THREE.Mesh(new THREE.PlaneGeometry(plateSize.x, plateSize.x * 224 / 1040), new THREE.MeshStandardMaterial({ map: plateTex, roughness: 0.45 }));
  plate.position.copy(plateCentre).add(new THREE.Vector3(0, 0, -0.004));
  plate.rotation.y = Math.PI;
  car.add(plate);
  const plateFront = detach("plate001");
  box.setFromObject(plateFront);
  plateFront.visible = false;
  const frontPlate = new THREE.Mesh(plate.geometry, new THREE.MeshStandardMaterial({ map: makePlate("RT 911"), roughness: 0.45 }));
  frontPlate.position.copy(box.getCenter(new THREE.Vector3())).add(new THREE.Vector3(0, 0, 0.004));
  car.add(frontPlate);

  /* ---------- What the free model lacks: engine, chassis, suspension ---------- */
  const cast = new THREE.MeshStandardMaterial({ color: 0xb4b7bb, roughness: 0.5, metalness: 1 });
  const steel = new THREE.MeshStandardMaterial({ color: 0x8a8d91, roughness: 0.35, metalness: 1 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x141516, roughness: 0.55, metalness: 0.4 });
  const titanium = new THREE.MeshStandardMaterial({ color: 0x9c8f86, roughness: 0.3, metalness: 1 });
  const rbox = (w, h, d, m, r = 0.03) => new THREE.Mesh(new RoundedBoxGeometry(w, h, d, 3, r), m);

  const front = wheels.filter((w) => w.centre.z > 0);
  const rear = wheels.filter((w) => w.centre.z < 0);
  const zF = front[0].centre.z, zR = rear[0].centre.z, track = Math.abs(front[0].centre.x);

  const engine = new THREE.Group();
  {
    const crank = rbox(0.62, 0.26, 0.5, cast); crank.position.set(0, 0.4, 0); engine.add(crank);
    [-1, 1].forEach((s) => {
      const bank = rbox(0.22, 0.2, 0.46, cast); bank.position.set(s * 0.4, 0.44, 0); bank.rotation.z = s * -0.12; engine.add(bank);
      const cover = rbox(0.12, 0.05, 0.44, dark, 0.02); cover.position.set(s * 0.5, 0.5, 0); cover.rotation.z = s * -0.12; engine.add(cover);
      const turbo = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.03, 16, 32), steel); turbo.position.set(s * 0.42, 0.56, -0.36); turbo.rotation.y = Math.PI / 2; engine.add(turbo);
      const housing = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.12, 24), steel); housing.position.set(s * 0.42, 0.56, -0.36); housing.rotation.z = Math.PI / 2; engine.add(housing);
      const pipe = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3([
        new THREE.Vector3(s * 0.42, 0.5, -0.4), new THREE.Vector3(s * 0.36, 0.34, -0.55), new THREE.Vector3(s * 0.32, 0.3, -0.75),
      ]), 20, 0.024, 12), titanium);
      engine.add(pipe);
      const tip = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.045, 0.12, 20, 1, true), titanium); tip.position.set(s * 0.32, 0.3, -0.8); tip.rotation.x = Math.PI / 2; engine.add(tip);
    });
    const plenum = rbox(0.5, 0.08, 0.34, dark, 0.02); plenum.position.set(0, 0.6, 0.02); engine.add(plenum);
    const gearbox = rbox(0.34, 0.26, 0.46, cast); gearbox.position.set(0, 0.36, 0.46); engine.add(gearbox);
    engine.position.set(0, 0, zR - 0.32);
  }
  car.add(engine);

  const chassis = new THREE.Group();
  {
    const floor = rbox(track * 1.65, 0.05, Math.abs(zF - zR) + 1.3, dark, 0.02); floor.position.set(0, 0.17, (zF + zR) / 2); chassis.add(floor);
    [-1, 1].forEach((s) => {
      const rail = rbox(0.08, 0.1, Math.abs(zF - zR) + 1.1, cast, 0.02); rail.position.set(s * track * 0.66, 0.25, (zF + zR) / 2); chassis.add(rail);
    });
    [zF, zR].forEach((z) => {
      const cross = rbox(track * 1.7, 0.07, 0.12, cast, 0.02); cross.position.set(0, 0.3, z); chassis.add(cross);
    });
    wheels.forEach((w) => {
      const x = w.side * (track - 0.16);
      const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, 0.46, 16), steel); strut.position.set(x, 0.52, w.centre.z); chassis.add(strut);
      const pts = [];
      for (let i = 0; i <= 160; i++) { const a = (i / 160) * Math.PI * 2 * 6; pts.push(new THREE.Vector3(x + Math.cos(a) * 0.065, 0.36 + (i / 160) * 0.3, w.centre.z + Math.sin(a) * 0.065)); }
      const spring = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 320, 0.011, 8), MAT.caliper);
      chassis.add(spring);
      const arm = rbox(track * 0.6, 0.04, 0.08, cast, 0.015); arm.position.set(w.side * track * 0.55, 0.3, w.centre.z); chassis.add(arm);
    });
  }
  car.add(chassis);

  // Soft contact shadow so the car sits on the road
  const shadow = (() => {
    const c = document.createElement("canvas"); c.width = 128; c.height = 256;
    const x = c.getContext("2d");
    const g = x.createRadialGradient(64, 64, 4, 64, 64, 62);
    g.addColorStop(0, "rgba(0,0,0,0.9)"); g.addColorStop(0.5, "rgba(0,0,0,0.6)"); g.addColorStop(1, "rgba(0,0,0,0)");
    x.setTransform(1, 0, 0, 2, 0, 0); x.fillStyle = g; x.fillRect(0, 0, 128, 128);
    const m = new THREE.Mesh(new THREE.PlaneGeometry(2.7, 5.6), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthWrite: false, opacity: 0.85 }));
    m.rotation.x = -Math.PI / 2; m.position.y = 0.004; m.renderOrder = 2;
    return m;
  })();
  car.add(shadow);

  /* ---------- Exploded-view rig ---------- */
  const rig = (obj, offset, rot) => ({ obj, base: obj.position.clone(), baseQ: obj.quaternion.clone(), offset, rot });
  const R = {
    body: [rig(body, new THREE.Vector3(0, 1.6, 0), new THREE.Euler(-0.035, 0, 0)), rig(spoiler, new THREE.Vector3(0, 1.6, 0)), rig(frontPlate, new THREE.Vector3(0, 1.6, 0)),
      rig(intercooler, new THREE.Vector3(0, 1.6, 0)), rig(headlights, new THREE.Vector3(0, 1.6, 0)), rig(taillights, new THREE.Vector3(0, 1.6, 0))],
    engine: [rig(engine, new THREE.Vector3(0, 0.62, -1.05)), rig(spoiler, new THREE.Vector3(0, 0.42, -0.6))],
    chassis: [rig(chassis, new THREE.Vector3(0, 0.62, 0))],
    lights: [rig(headlights, new THREE.Vector3(0, 0.05, 0.75)), rig(taillights, new THREE.Vector3(0, 0.05, -0.75))],
    wheels: wheels.map((w) => rig(w.group, new THREE.Vector3(w.side * 0.75, 0, 0))),
    plate: [rig(plate, new THREE.Vector3(0, 1.05, -1.25))],
  };
  // Combine every offset acting on one object (the spoiler rides on the body, then lifts further)
  const byObj = new Map();
  Object.entries(R).forEach(([k, list]) => list.forEach((r) => {
    if (!byObj.has(r.obj)) byObj.set(r.obj, { base: r.base, baseQ: r.baseQ, terms: [] });
    byObj.get(r.obj).terms.push({ k, offset: r.offset, rot: r.rot });
  }));
  const tmpV = new THREE.Vector3(), tmpQ = new THREE.Quaternion();
  const ease = (t) => t * t * (3 - 2 * t);
  function applyExplode() {
    byObj.forEach((st, obj) => {
      tmpV.copy(st.base);
      obj.quaternion.copy(st.baseQ);
      st.terms.forEach((t) => {
        const a = ease(S[t.k]);
        tmpV.addScaledVector(t.offset, a);
        if (t.rot) obj.quaternion.premultiply(tmpQ.setFromEuler(new THREE.Euler(t.rot.x * a, t.rot.y * a, t.rot.z * a)));
      });
      obj.position.copy(tmpV);
    });
    const wa = ease(S.wheels);
    wheels.forEach((w) => w.tyre.position.copy(w.tyreBase).addScaledVector(w.outLocal, ease(Math.max(0, S.wheels * 1.6 - 0.6))));
    plate.scale.setScalar(1 + 1.5 * ease(S.plate));
    MAT.headlight.emissiveIntensity = 0.25 + 3.2 * ease(S.lights);
    MAT.taillight.emissiveIntensity = 0.5 + 2.5 * ease(S.lights);
    shadow.material.opacity = 0.85 * (1 - S.paper) * (1 - 0.4 * wa);
    void wa;
  }

  /* ---------- The SOLIDWORKS drawing: a scan turns the car into a CAD line drawing ---------- */
  const realClip = new THREE.Plane(new THREE.Vector3(0, 0, -1), 10);
  const paperClip = new THREE.Plane(new THREE.Vector3(0, 0, 1), -10);
  const paperMat = new THREE.MeshBasicMaterial({ color: 0xf2f1ed, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, clippingPlanes: [paperClip] });
  const lineMat = new THREE.LineBasicMaterial({ color: 0x16181b, clippingPlanes: [paperClip] });
  const paperParts = [];
  car.updateMatrixWorld(true);
  car.traverse((o) => {
    if (!o.isMesh || o === shadow || o.material === paperMat) return;
    if (o.material.transparent && o.material.opacity === 0) return; // rim blur discs
    o.material.clippingPlanes = [realClip];
    const fill = new THREE.Mesh(o.geometry, paperMat);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(o.geometry, 28), lineMat);
    fill.visible = edges.visible = false;
    o.add(fill, edges);
    paperParts.push(fill, edges);
  });
  Object.values(MAT).forEach((m) => { m.clippingPlanes = [realClip]; });
  [cast, steel, dark, titanium].forEach((m) => { m.clippingPlanes = [realClip]; });

  const scan = new THREE.Mesh(
    new THREE.PlaneGeometry(2.6, 1.9),
    new THREE.MeshBasicMaterial({ color: 0xf0c419, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending })
  );
  scan.position.y = 0.75;
  car.add(scan);

  function applyDrawing() {
    // sweep from the nose (+z) to the tail (-z)
    const s = THREE.MathUtils.lerp(2.9, -2.9, ease(S.draw));
    realClip.constant = s;
    paperClip.constant = -s;
    const on = S.draw > 0.001;
    paperParts.forEach((p) => { p.visible = on; });
    scan.position.z = s;
    scan.material.opacity = on && S.draw < 0.999 ? 0.55 : 0;
  }

  /* ---------- Post: rolling-shot motion blur, bloom, grade ---------- */
  const motionShader = {
    uniforms: {
      tBg: { value: null }, uInvVP: { value: new THREE.Matrix4() }, uVP: { value: new THREE.Matrix4() },
      uCam: { value: new THREE.Vector3() }, uDelta: { value: 0 }, uPaper: { value: 0 },
    },
    vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }",
    fragmentShader: `
      uniform sampler2D tBg; uniform mat4 uInvVP, uVP; uniform vec3 uCam; uniform float uDelta, uPaper;
      varying vec2 vUv;
      void main(){
        vec2 ndc = vUv * 2. - 1.;
        vec4 w = uInvVP * vec4(ndc, 1., 1.); w /= w.w;
        vec3 dir = normalize(w.xyz - uCam);
        vec2 mv = vec2(0.);
        // Only the road under us moves: find the ground point for this pixel and
        // see where it lands after the car travels uDelta metres.
        if (dir.y < -0.0005 && uDelta > 0.) {
          float t = -uCam.y / dir.y;
          if (t < 130.) {
            vec3 P = uCam + dir * t;
            vec4 q = uVP * vec4(P - vec3(0., 0., uDelta), 1.); q /= q.w;
            mv = (q.xy * .5 + .5) - vUv;
            float l = length(mv); if (l > .3) mv *= .3 / l;
          }
        }
        vec3 col = vec3(0.);
        const int N = ${MOBILE ? 12 : 28};
        for (int i = 0; i < N; i++) { float f = float(i) / float(N - 1) - .5; col += texture2D(tBg, vUv + mv * f).rgb; }
        col /= float(N);
        col = mix(col, vec3(.89, .885, .86), uPaper);
        gl_FragColor = vec4(col, 1.);
      }`,
  };
  class RollingShotPass extends Pass {
    constructor() {
      super();
      this.bg = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType });
      this.quad = new FullScreenQuad(new THREE.ShaderMaterial(motionShader));
    }
    setSize(w, h) { this.bg.setSize(w, h); }
    render(r, writeBuffer) {
      camera.layers.set(BG_LAYER);
      r.setRenderTarget(this.bg); r.clear(); r.render(scene, camera);
      const u = this.quad.material.uniforms;
      u.tBg.value = this.bg.texture;
      u.uVP.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
      u.uInvVP.value.copy(u.uVP.value).invert();
      u.uCam.value.copy(camera.position);
      r.setRenderTarget(this.renderToScreen ? null : writeBuffer); r.clear();
      this.quad.render(r);
      camera.layers.set(0);
      const ac = r.autoClear; r.autoClear = false; r.clearDepth();
      r.render(scene, camera);
      r.autoClear = ac;
    }
  }
  const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: MOBILE ? 0 : 4 }));
  const rolling = new RollingShotPass();
  composer.addPass(rolling);
  if (!MOBILE) composer.addPass(new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.22, 0.5, 0.92));
  composer.addPass(new OutputPass());
  const grade = new ShaderPass({
    uniforms: { tDiffuse: { value: null }, uTime: { value: 0 }, uVig: { value: 0.28 } },
    vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
    fragmentShader: `uniform sampler2D tDiffuse; uniform float uTime, uVig; varying vec2 vUv;
      float h(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
      void main(){ vec4 c = texture2D(tDiffuse, vUv);
        float d = distance(vUv, vec2(.5)); c.rgb *= 1. - uVig * smoothstep(.35, .85, d);
        c.rgb += (h(vUv * 1000. + uTime) - .5) * .028;
        gl_FragColor = c; }`,
  });
  composer.addPass(grade);
  composer.setPixelRatio(renderer.getPixelRatio());
  composer.setSize(innerWidth, innerHeight);

  /* ---------- Story state, written by scroll ---------- */
  const S = {
    cx: 3.6, cy: 0.85, cz: 7.2, tx: -1.1, ty: 0.65, tz: 0.85, fov: 30,
    speed: 30, body: 0, engine: 0, chassis: 0, lights: 0, wheels: 0, plate: 0,
    draw: 0, paper: 0, step: 0, panel: 0,
  };

  const lenis = new Lenis({ autoRaf: false, anchors: true });
  lenis.on("scroll", ScrollTrigger.update);
  gsap.ticker.lagSmoothing(0);
  gsap.registerPlugin(ScrollTrigger);

  gsap.set(".hero-copy", { autoAlpha: 1 });
  const tl = gsap.timeline({ paused: true, defaults: { ease: "power2.inOut" } });
  const cam = (t, d, x, y, z, tx, ty, tz, fov) => tl.to(S, { cx: x, cy: y, cz: z, tx, ty, tz, fov, duration: d }, t);
  const show = (sel, t, d = 0.35) => tl.fromTo(sel, { autoAlpha: 0, y: 18 }, { autoAlpha: 1, y: 0, duration: d, ease: "power2.out" }, t);
  const hide = (sel, t, d = 0.35) => tl.to(sel, { autoAlpha: 0, y: -12, duration: d, ease: "power2.in" }, t);
  const step = (n, t) => tl.to(S, { step: n, duration: 0.01, ease: "none" }, t);

  // Hero: rolling shot, then swing to the side profile
  cam(0, 2.0, 7.6, 1.05, 0.9, 0, 0.6, 0.2, 26);
  hide(".hero-copy", 1.4, 0.5);
  // Brake and pull over
  tl.to(S, { speed: 0, duration: 1.3, ease: "power2.out" }, 2.0);
  cam(2.0, 1.4, -6.6, 1.9, 7.2, 0, 0.6, 0, 30);
  show("#solidworks", 3.1, 0.4);
  tl.to(S, { panel: 1, duration: 0.5 }, 3.0);
  // Teardown, one part at a time
  const parts = [
    ["body", 3.6, [-7.4, 2.4, 7.6, 0, 1.15, 0, 32]],
    ["engine", 4.9, [-5.4, 2.1, -6.8, 0, 0.95, -1.7, 32]],
    ["chassis", 6.2, [-8.6, 1.5, 3.4, 0, 0.95, 0, 30]],
    ["lights", 7.5, [-3.6, 2.5, 7.6, 0, 2.05, 1.9, 30]],
    ["wheels", 8.8, [-5.9, 1.2, 4.5, -0.6, 0.45, 0.6, 30]],
    ["plate", 10.1, [-1.7, 1.6, -7.2, 0, 1.25, -3.3, 26]],
  ];
  parts.forEach(([k, t, c], i) => {
    step(i + 1, t);
    cam(t, 1.0, ...c);
    tl.to(S, { [k]: 1, duration: 0.9 }, t + 0.1);
  });
  // Put it back together, then the drawing generates itself
  tl.to(S, { body: 0, engine: 0, chassis: 0, lights: 0, wheels: 0, plate: 0, duration: 0.8 }, 11.2);
  step(7, 11.2);
  cam(11.2, 1.0, -15.5, 0.68, 0.0, 0, 0.62, 0, 19);
  tl.to(S, { draw: 1, duration: 0.9, ease: "power1.inOut" }, 12.1);
  tl.to(S, { paper: 1, duration: 0.6 }, 12.3);
  tl.to(S, { draw: 0, paper: 0, duration: 0.7 }, 13.4);
  // Drive off toward the next stop
  hide("#solidworks", 14.0, 0.4);
  tl.to(S, { panel: 0, duration: 0.5 }, 14.0);
  step(8, 14.0);
  tl.to(S, { speed: 30, duration: 1.4, ease: "power2.in" }, 14.1);
  cam(14.1, 1.6, 9.6, 1.1, -2.6, 0, 0.6, 0.4, 28);
  show(".next-copy", 15.3, 0.4);
  tl.to({}, { duration: 0.6 }, 16.0);

  ScrollTrigger.create({ trigger: "#story", start: "top top", end: "bottom bottom", scrub: 0.8, animation: tl });

  /* ---------- Labels that follow the parts ---------- */
  const tagLayer = document.getElementById("tags");
  const leaders = tagLayer.querySelector(".leaders");
  // Anchor points are measured once on the assembled car, then follow each part's displacement.
  const topOf = (o, dx = 0, dy = 0, dz = 0) => {
    const b = new THREE.Box3().setFromObject(o);
    const c = b.getCenter(new THREE.Vector3());
    return new THREE.Vector3(c.x + dx, b.max.y + dy, c.z + dz);
  };
  const tagWheel = wheels.find((w) => w.side < 0 && w.centre.z > 0);
  const disp = (o) => o.position.clone().sub(byObj.get(o).base);
  const TAGS = {
    body: { text: "Body: the story", obj: body, anchor: topOf(body, -0.15, 0, 0.1) },
    engine: { text: "Engine: the core tech", obj: engine, anchor: topOf(engine) },
    chassis: { text: "Chassis: how it's built", obj: chassis, anchor: topOf(chassis, -track * 0.66, -0.25, 0.6) },
    lights: { text: "Lights: the results", obj: headlights, anchor: topOf(headlights, -0.42, -0.02, 0.05) },
    wheels: { text: "Wheels: where it met the road", obj: tagWheel.group, anchor: tagWheel.centre.clone().add(new THREE.Vector3(-0.3, tagWheel.radius * 0.6, 0)) },
    plate: { text: "Plate: name and links", obj: plate, anchor: plateCentre.clone().add(new THREE.Vector3(0, 0.12, 0)) },
  };
  Object.values(TAGS).forEach((t) => { t.at = () => t.anchor.clone().add(disp(t.obj)); });
  const ORDER = ["body", "engine", "chassis", "lights", "wheels", "plate"];
  Object.entries(TAGS).forEach(([k, t]) => {
    t.el = document.createElement("div"); t.el.className = "tag"; t.el.textContent = t.text; tagLayer.appendChild(t.el);
    t.line = document.createElementNS("http://www.w3.org/2000/svg", "line"); leaders.appendChild(t.line);
    t.dot = document.createElementNS("http://www.w3.org/2000/svg", "circle"); t.dot.setAttribute("r", 4); leaders.appendChild(t.dot);
  });
  const toScreen = (v) => { v.project(camera); return [(v.x * 0.5 + 0.5) * innerWidth, (-v.y * 0.5 + 0.5) * innerHeight]; };
  function updateTags() {
    const active = ORDER[Math.round(S.step) - 1];
    ORDER.forEach((k) => {
      const t = TAGS[k];
      const on = k === active && S[k] > 0.85;
      t.el.classList.toggle("is-on", on);
      t.line.style.opacity = t.dot.style.opacity = on ? 1 : 0;
      if (!on) return;
      const [x, y] = toScreen(t.at());
      const lx = x + 70, ly = y - 56;
      t.el.style.transform = `translate(${lx}px, ${ly - 18}px)`;
      t.line.setAttribute("x1", x); t.line.setAttribute("y1", y); t.line.setAttribute("x2", lx); t.line.setAttribute("y2", ly);
      t.dot.setAttribute("cx", x); t.dot.setAttribute("cy", y);
    });
  }

  /* ---------- CAD dimensions over the drawing ---------- */
  const drawingLayer = document.getElementById("drawing");
  const dims = drawingLayer.querySelector(".dims");
  const box2 = new THREE.Box3().setFromObject(body);
  const L = { zMin: box2.min.z, zMax: box2.max.z, yMax: box2.max.y };
  function updateDims() {
    drawingLayer.style.opacity = S.paper;
    if (S.paper < 0.01) return;
    const p = (x, y, z) => toScreen(new THREE.Vector3(x, y, z));
    const [fx, fy] = p(0, -0.22, L.zMax), [rx] = p(0, -0.22, L.zMin);
    const [, gy] = p(0, 0, L.zMax), [, ty] = p(0, L.yMax, L.zMax);
    const hx = Math.max(fx, rx) + 34;
    const [wf] = p(0, 0, zF), [wr] = p(0, 0, zR), [, wy] = p(0, -0.5, 0);
    const lo = Math.min(fx, rx), hi = Math.max(fx, rx);
    const wlo = Math.min(wf, wr), whi = Math.max(wf, wr);
    dims.innerHTML = `
      <path d="M${lo},${fy} H${hi} M${lo},${fy - 8} V${fy + 8} M${hi},${fy - 8} V${fy + 8}"/>
      <text x="${(lo + hi) / 2}" y="${fy - 8}" text-anchor="middle">4,535</text>
      <path d="M${wlo},${wy} H${whi} M${wlo},${wy - 8} V${wy + 8} M${whi},${wy - 8} V${wy + 8}"/>
      <text x="${(wlo + whi) / 2}" y="${wy - 8}" text-anchor="middle">2,450</text>
      <path d="M${hx},${gy} V${ty} M${hx - 8},${gy} H${hx + 8} M${hx - 8},${ty} H${hx + 8}"/>
      <text x="${hx + 10}" y="${(gy + ty) / 2 + 4}">1,303</text>`;
  }

  /* ---------- Spec list follows the teardown ---------- */
  const panel = document.getElementById("solidworks");
  const items = [...panel.querySelectorAll(".spec li")];
  let lastStep = -1;
  function updatePanel() {
    const n = Math.round(S.step);
    if (n !== lastStep) {
      items.forEach((li) => li.classList.toggle("is-active", +li.dataset.step === n));
      lastStep = n;
    }
    panel.classList.toggle("on-paper", S.paper > 0.5);
    root.classList.toggle("paper", S.paper > 0.5);
  }

  /* ---------- Render loop ---------- */
  const look = new THREE.Vector3(S.tx, S.ty, S.tz);
  const camPos = camera.position;
  let dist = 0, spin = 0, last = performance.now(), t0 = last;
  const GROUND_LOOP = 12;
  const offset = new THREE.Vector3();

  function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    lenis.raf(now);
    const k = 1 - Math.exp(-dt * 3.2);

    // Camera glides toward the scroll-defined shot
    camPos.x += (S.cx - camPos.x) * k; camPos.y += (S.cy - camPos.y) * k; camPos.z += (S.cz - camPos.z) * k;
    look.x += (S.tx - look.x) * k; look.y += (S.ty - look.y) * k; look.z += (S.tz - look.z) * k;
    camera.fov += (S.fov - camera.fov) * k;
    const v = S.speed;
    const shake = v / 30;
    const tt = (now - t0) / 1000;
    camera.position.y += Math.sin(tt * 23) * 0.0025 * shake;
    camera.lookAt(look.x + Math.sin(tt * 17) * 0.004 * shake, look.y, look.z);
    // Keep the car centred in the space the copy panel leaves free
    const pr = panel.getBoundingClientRect();
    if (innerWidth > 760) camera.setViewOffset(innerWidth, innerHeight, -(pr.right / 2) * S.panel, 0, innerWidth, innerHeight);
    else camera.setViewOffset(innerWidth, innerHeight, 0, (pr.height / 2) * S.panel, innerWidth, innerHeight);
    camera.updateProjectionMatrix();

    // Driving: the road slides under the car; when stopped it settles back
    dist += v * dt;
    if (v > 0.5) {
      offset.z = -(((dist % GROUND_LOOP) + GROUND_LOOP) % GROUND_LOOP);
    } else {
      offset.z += (0 - offset.z) * (1 - Math.exp(-dt * 2.5));
    }
    ground.position.set(LANE, ENV_HEIGHT - 0.01, offset.z);
    rolling.quad.material.uniforms.uDelta.value = v * (1 / 24);
    rolling.quad.material.uniforms.uPaper.value = S.paper;

    // Wheels, suspension, body
    spin += (v / 0.33) * dt;
    const visual = Math.min(v / 0.33, 7) * dt;
    wheels.forEach((w) => {
      w.pivot.quaternion.setFromAxisAngle(w.axis, (w.pivot.userData.a = (w.pivot.userData.a || 0) + visual * w.side * -1));
      w.blur.material.opacity = THREE.MathUtils.clamp((v - 4) / 10, 0, 0.92);
    });
    applyExplode();
    body.position.y += Math.sin(tt * 11) * 0.0035 * shake + Math.sin(tt * 3.1) * 0.002 * shake;
    applyDrawing();

    grade.uniforms.uTime.value = tt;
    grade.uniforms.uVig.value = 0.28 * (1 - S.paper);
    composer.render(dt);
    updateTags();
    updateDims();
    updatePanel();
    requestAnimationFrame(frame);
  }

  addEventListener("resize", () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
    composer.setSize(innerWidth, innerHeight);
  });

  // Warm the GPU (compile shaders) before revealing
  renderer.compile(scene, camera);
  requestAnimationFrame(frame);
  bar.style.width = "100%";
  setTimeout(() => document.getElementById("loader").classList.add("is-done"), 250);
  window.__drive = { S, tl, camera, scene, ScrollTrigger };
  if (Q.has("top")) { // debug: look straight down to line the road up with the car
    S.cx = 0.01; S.cy = 40; S.cz = 0; S.tx = 0; S.ty = 0; S.tz = 0; S.fov = 50; S.speed = 0;
    ScrollTrigger.getAll().forEach((t) => t.disable());
  }
}
