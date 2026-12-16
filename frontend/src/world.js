// The 3D world: renderer, lights, road, ego car, tracked objects, planned path.
// Road coordinates from the backend: x = metres right, z = metres ahead.
// Three.js mapping:                  (x, 0, -z)
//
// Visual language (modelled on production autopilot visualisations):
//  * calm grey road users, our car in white, the vehicle we follow ("lead") in blue,
//    caution / danger as amber / red tints, parked vehicles dimmed;
//  * a blue planned-path ribbon in front of the car that bends with the road;
//  * the world only moves when WE move (road scroll = measured ego speed), wheels spin
//    with ground speed, brake lights glow on stopped traffic;
//  * objects fade in and out instead of popping, and are placed by their NEAR face.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { makeModel, makeCar, PALETTE } from './models.js';
import { createRiskField } from './riskField.js';
import { createCameraProjection } from './cameraProjection.js';
import { Environment } from './environment.js';

const LEVEL_COLOR = { safe: 0x3ddc84, caution: 0xffb020, danger: 0xff4d4f };
const PATH_BLUE = 0x3e7bff;
const toV3 = (x, z, y = 0) => new THREE.Vector3(x, y, -z);
const VEHICLES = new Set(['car', 'truck', 'bus', 'auto-rickshaw', 'motorcycle', 'bicycle']);
const ROAD_LEN = 240, ROAD_SEG = 120, ROAD_Z0 = -15;   // road mesh covers 15 m behind .. 225 m ahead
const wrapAngle = (a) => Math.atan2(Math.sin(a), Math.cos(a));

function asphaltTexture() {
  // Canvas texture: fine asphalt grain, darker dusty shoulders and faint road-edge lines.
  // Scrolled by the measured ego speed (22 m of road per texture repeat).
  const c = document.createElement('canvas');
  c.width = 512; c.height = 512;
  const g = c.getContext('2d');
  g.fillStyle = '#2b2f36'; g.fillRect(0, 0, 512, 512);
  const px = (m) => 256 + m * (512 / 24);     // 24 m wide strip
  g.fillStyle = '#1d2026';
  g.fillRect(0, 0, px(-5.8), 512); g.fillRect(px(5.8), 0, 512, 512);
  for (let i = 0; i < 2600; i++) {             // grain + patches (makes motion visible)
    const v = Math.random() < 0.5 ? 58 : 26;
    g.fillStyle = `rgba(${v},${v + 2},${v + 6},${0.25 + Math.random() * 0.35})`;
    g.fillRect(Math.random() * 512, Math.random() * 512, 1 + Math.random() * 3, 1 + Math.random() * 6);
  }
  g.fillStyle = 'rgba(170,178,190,0.45)';
  for (const m of [-5.6, 5.6]) g.fillRect(px(m) - 1.5, 0, 3, 512);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = THREE.ClampToEdgeWrapping; t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(1, ROAD_LEN / 22);
  t.anisotropy = 8;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function fadeTexture() {
  // planned-path ribbon: bright near the car, fading out ahead, soft edges
  const c = document.createElement('canvas');
  c.width = 64; c.height = 256;
  const g = c.getContext('2d');
  const along = g.createLinearGradient(0, 256, 0, 0);
  along.addColorStop(0, 'rgba(255,255,255,0.0)');
  along.addColorStop(0.06, 'rgba(255,255,255,0.75)');
  along.addColorStop(0.6, 'rgba(255,255,255,0.45)');
  along.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = along; g.fillRect(0, 0, 64, 256);
  g.globalCompositeOperation = 'destination-in';
  const across = g.createLinearGradient(0, 0, 64, 0);
  across.addColorStop(0, 'rgba(0,0,0,0.25)'); across.addColorStop(0.18, 'rgba(0,0,0,1)');
  across.addColorStop(0.82, 'rgba(0,0,0,1)'); across.addColorStop(1, 'rgba(0,0,0,0.25)');
  g.fillStyle = across; g.fillRect(0, 0, 64, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class World {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.25;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0d1014);
    this.scene.fog = new THREE.Fog(0x0d1014, 45, 110);

    this.camera = new THREE.PerspectiveCamera(50, 1, 0.1, 400);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enabled = false;
    this.view = 'chase';

    this.hemi = new THREE.HemisphereLight(0xdfe6ff, 0x14171c, 1.1);
    this.scene.add(this.hemi);
    const sun = (this.sun = new THREE.DirectionalLight(0xffffff, 1.6));
    sun.position.set(-12, 30, 10);
    sun.target.position.set(0, 0, -20);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0005;
    Object.assign(sun.shadow.camera, { left: -25, right: 25, top: 45, bottom: -45, near: 1, far: 100 });
    this.scene.add(sun, sun.target);

    // road: many segments along its length so it can BEND with the road curvature
    this.roadTex = asphaltTexture();
    this.roadMat = new THREE.MeshStandardMaterial({ map: this.roadTex, roughness: 0.95 });
    const roadGeo = new THREE.PlaneGeometry(24, ROAD_LEN, 1, ROAD_SEG).rotateX(-Math.PI / 2);
    roadGeo.translate(0, 0, -(ROAD_Z0 + ROAD_LEN / 2));
    this.roadBase = roadGeo.attributes.position.array.slice();
    const road = (this.road = new THREE.Mesh(roadGeo, this.roadMat));
    road.receiveShadow = true;
    this.scene.add(road);
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(500, 500).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0x0f1216, roughness: 1 }),
    );
    ground.position.y = -0.02;
    ground.receiveShadow = true;
    this.scene.add(ground);
    this.curv = 0;      // smoothed road curvature (1/m), + = bending right

    // planned path ("where we are going"): a fading blue ribbon
    this.pathMat = new THREE.MeshBasicMaterial({ color: PATH_BLUE, map: fadeTexture(), transparent: true,
      depthWrite: false, side: THREE.DoubleSide });
    this.planned = new THREE.Mesh(new THREE.BufferGeometry(), this.pathMat);
    this.planned.renderOrder = 2;
    this.scene.add(this.planned);

    // risk field (custom shader)
    this.riskField = createRiskField();
    this.riskField.mesh.visible = false;
    this.scene.add(this.riskField.mesh);

    // live camera image projected onto the road (inverse perspective mapping)
    this.projection = createCameraProjection(document.getElementById('frame'));
    this.scene.add(this.projection.mesh);

    // detected lane boundaries (ribbons rebuilt from back-projected points)
    this.laneMeshes = ['left', 'right'].map(() => {
      const m = new THREE.Mesh(new THREE.BufferGeometry(),
        new THREE.MeshBasicMaterial({ color: 0xe8ecf2, transparent: true, opacity: 0.85, depthWrite: false, side: THREE.DoubleSide }));
      m.renderOrder = 3;
      m.visible = false;
      this.scene.add(m);
      return m;
    });

    // ego car
    this.ego = makeCar({ ego: true, color: PALETTE.ego });
    this.ego.position.z = this.ego.userData.length / 2;   // our front bumper at z = 0
    this.scene.add(this.ego);
    this.egoState = { speed: 0, kmh: 0, yaw_rate: 0, moving: false };
    this.egoSpeed = 0;
    // soft aura under our car (blue = fine, amber / red follow the threat level, like a production cluster)
    const ac = document.createElement('canvas'); ac.width = ac.height = 128;
    const ag = ac.getContext('2d'), grad = ag.createRadialGradient(64, 64, 4, 64, 64, 62);
    grad.addColorStop(0, 'rgba(255,255,255,0.55)'); grad.addColorStop(0.55, 'rgba(255,255,255,0.18)'); grad.addColorStop(1, 'rgba(255,255,255,0)');
    ag.fillStyle = grad; ag.fillRect(0, 0, 128, 128);
    this.aura = new THREE.Mesh(new THREE.PlaneGeometry(8.5, 11).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(ac), color: PATH_BLUE, transparent: true, opacity: 0.55,
        depthWrite: false, blending: THREE.AdditiveBlending }));
    this.aura.position.set(0, 0.03, -this.ego.userData.length / 2 + 0.5);
    this.aura.renderOrder = 1;
    this.scene.add(this.aura);

    this.env = new Environment(this);

    this.entities = new Map();   // id -> entity
    this.selectedId = null;
    this.leadId = null;
    this.showPaths = false;
    this.showLabels = false;
    this.raycaster = new THREE.Raycaster();
    this.onSelect = () => {};

    this.renderer.domElement.addEventListener('click', (e) => this._pick(e));
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
    this.setView('chase');
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.container;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setView(v) {
    this.view = v;
    this.controls.enabled = v === 'orbit';
    if (v === 'orbit') {
      this.camera.position.set(-18, 16, 14);
      this.controls.target.set(0, 0, -15);
      this.controls.update();
    }
  }

  // ---- data in ------------------------------------------------------------
  applyScene(scene) {
    this.egoState = scene.ego || { speed: 0, kmh: 0, yaw_rate: 0, moving: false };
    const seen = new Set();
    for (const o of scene.objects) {
      seen.add(o.id);
      let e = this.entities.get(o.id);
      // class can change after a few frames (e.g. car -> auto-rickshaw verdict, rider count)
      if (e && (e.data.cls !== o.cls || (e.data.riders || 0) !== (o.riders || 0))) {
        const keepPos = e.model.position.clone(), keepYaw = e.model.rotation.y;
        this._removeEntity(e, true);
        e = this._createEntity(o);
        e.model.position.copy(keepPos);
        e.model.rotation.y = keepYaw;
        e.fade = 1;
      }
      if (!e) e = this._createEntity(o);
      e.data = o;
      e.yaw = o.yaw ?? 0;
      // the backend gives the NEAR point; shift the model back by its half extent along z
      const { length: L = 1, width: W = 1 } = e.model.userData;
      const ez = (L / 2) * Math.abs(Math.cos(e.yaw)) + (W / 2) * Math.abs(Math.sin(e.yaw));
      e.target.copy(toV3(o.x, o.z + ez));
      e.lastSeen = performance.now();
      e.missing = false;
      this._updatePath(e);
    }
    for (const [id, e] of this.entities) if (!seen.has(id)) e.missing = true;
    this.leadId = this._findLead(scene.objects);
    this.level = scene.summary.level;
    this._updateLanes(scene.lanes);
    this.projection.update(scene.camera);
    this._updatePlannedPath(scene);
  }

  /** The vehicle we are following: closest road user ahead inside our corridor. */
  _findLead(objects) {
    let best = null;
    for (const o of objects) {
      if (!VEHICLES.has(o.cls) || o.z < 1 || o.z > 60 || Math.abs(o.x) > 1.7) continue;
      if (o.vz_abs != null && o.vz_abs < -1.5) continue;     // oncoming, not a lead
      if (!best || o.z < best.z) best = o;
    }
    return best ? best.id : null;
  }

  /** Flat ribbon mesh along a polyline of road points [[x, z], ...]. */
  _ribbon(geo, pts, half, y, withUv = false) {
    const pos = [], idx = [], uv = [];
    let acc = 0;
    const total = pts.reduce((s, p, k) => (k ? s + Math.hypot(p[0] - pts[k - 1][0], p[1] - pts[k - 1][1]) : 0), 0) || 1;
    pts.forEach(([x, z], k) => {
      const [x2, z2] = pts[Math.min(k + 1, pts.length - 1)];
      const [x0, z0] = pts[Math.max(k - 1, 0)];
      if (k) acc += Math.hypot(x - pts[k - 1][0], z - pts[k - 1][1]);
      let dx = x2 - x0, dz = z2 - z0;
      const len = Math.hypot(dx, dz) || 1;
      dx /= len; dz /= len;
      const nx = -dz * half, nz = dx * half;
      pos.push(x + nx, y, -(z + nz), x - nx, y, -(z - nz));
      uv.push(1, acc / total, 0, acc / total);
      if (k < pts.length - 1) idx.push(2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 1, 2 * k + 3, 2 * k + 2);
    });
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    if (withUv) geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeBoundingSphere();
  }

  /** Planned path + road curvature, from (in order of trust): detected lanes, the
   *  virtual lane through traffic (unmarked Indian roads), or our own yaw rate. */
  _updatePlannedPath(scene) {
    const v = this.egoState.speed || 0;
    const reach = Math.min(Math.max(10 + v * 2.6, 12), 48);       // look further ahead when faster
    let pts = null, curv = null;
    const L = scene.lanes;
    if (L?.left && L?.right) {
      const n = Math.min(L.left.length, L.right.length);
      pts = [];
      for (let i = 0; i < n; i++) pts.push([(L.left[i][0] + L.right[i][0]) / 2, (L.left[i][1] + L.right[i][1]) / 2]);
      pts.sort((a, b) => a[1] - b[1]);
      curv = this._fitCurvature(pts);
    } else if (scene.india?.virtual_lane?.points?.length > 1) {
      pts = [[0, 0], ...scene.india.virtual_lane.points];
    }
    if (curv == null) curv = this.egoState.moving ? (this.egoState.yaw_rate || 0) / Math.max(v, 3) : 0;
    this.curvTarget = Math.max(-0.02, Math.min(0.02, curv));
    if (!pts) {   // no lanes, no virtual lane: follow our own turning arc
      pts = [];
      for (let z = 0; z <= reach; z += 2) pts.push([this.curvTarget * z * z / 2, z]);
    }
    pts = pts.filter((p) => p[1] <= reach);
    if (pts.length < 2) { this.planned.visible = false; return; }
    if (pts[0][1] > 0.5) pts.unshift([0, 0]);
    this._ribbon(this.planned.geometry, pts, 0.95, 0.03, true);
    this.planned.visible = true;
    const lvl = this.level;
    const vl = scene.india?.virtual_lane;
    const tight = vl?.min_gap != null && vl.min_gap < 2.4;
    this.aura.material.color.setHex(lvl === 'danger' ? LEVEL_COLOR.danger : lvl === 'caution' ? LEVEL_COLOR.caution : PATH_BLUE);
    this.aura.material.opacity = lvl === 'danger' ? 0.75 : 0.5;
    this.pathMat.color.setHex(lvl === 'danger' ? LEVEL_COLOR.danger : lvl === 'caution' || tight ? LEVEL_COLOR.caution : PATH_BLUE);
  }

  _fitCurvature(pts) {
    // least squares x = a + b z + c z^2 -> curvature ~ 2c
    let S = [0, 0, 0, 0, 0], T = [0, 0, 0];
    for (const [x, z] of pts) {
      const z2 = z * z;
      S[0] += 1; S[1] += z; S[2] += z2; S[3] += z2 * z; S[4] += z2 * z2;
      T[0] += x; T[1] += x * z; T[2] += x * z2;
    }
    const M = [[S[0], S[1], S[2]], [S[1], S[2], S[3]], [S[2], S[3], S[4]]];
    const det = (m) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(M);
    if (Math.abs(D) < 1e-9) return null;
    const Mc = M.map((r, i) => [r[0], r[1], T[i]]);
    return 2 * det(Mc) / D;
  }

  _updateLanes(lanes) {
    ['left', 'right'].forEach((side, i) => {
      const mesh = this.laneMeshes[i];
      const pts = lanes?.[side];
      if (!pts || pts.length < 2) { mesh.visible = false; return; }
      this._ribbon(mesh.geometry, pts, 0.07, 0.05);
      mesh.material.color.setHex(lanes.departure === side ? 0xff4d4f : 0xe8ecf2);
      mesh.visible = true;
    });
  }

  _createEntity(o) {
    const model = makeModel(o.cls, o.riders);
    model.position.copy(toV3(o.x, o.z));
    model.rotation.y = -(o.yaw ?? 0);
    model.userData.id = o.id;
    model.traverse((m) => (m.userData.id = o.id));
    model.add((model.userData.label = this._label(o)));

    // ground halo: only shown for hazards and the selected object
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(1.0, 1.18, 48).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: LEVEL_COLOR.safe, transparent: true, opacity: 0.8, depthWrite: false }),
    );
    const r = Math.max(model.userData.length || 1, model.userData.width || 1) * 0.55 + 0.3;
    ring.scale.setScalar(r);
    ring.position.y = 0.04;
    model.add(ring);

    const mats = new Set();
    model.traverse((m) => { if (m.isMesh && m !== ring) mats.add(m.material); });
    const body = model.userData.body;

    const pathGeo = new THREE.BufferGeometry();
    const path = new THREE.Line(pathGeo, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.6 }));
    const dots = new THREE.Points(pathGeo, new THREE.PointsMaterial({
      color: 0xffffff, size: 0.4, map: this._dotTexture(), alphaTest: 0.5, transparent: true, opacity: 0.85 }));
    this.scene.add(model, path, dots);

    const e = {
      id: o.id, model, ring, path, dots, target: model.position.clone(), data: o, yaw: o.yaw ?? 0,
      mats: [...mats], fade: 0, baseColor: body?.color?.clone(), absSpeed: Math.hypot(o.vx_abs ?? 0, o.vz_abs ?? 0),
      accel: 0, lastSeen: performance.now(), missing: false,
    };
    this._setOpacity(e, 0);
    this.entities.set(o.id, e);
    return e;
  }

  _setOpacity(e, a) {
    const transparent = a < 0.999;
    for (const m of e.mats) {
      if (m.transparent !== transparent) { m.transparent = transparent; m.needsUpdate = true; }
      m.opacity = a;
      m.depthWrite = !transparent || a > 0.6;
    }
    if (e.model.userData.label) e.model.userData.label.material.opacity = a;
  }

  _dotTexture() {
    if (!this._dotTex) {
      const c = document.createElement('canvas');
      c.width = c.height = 32;
      const g = c.getContext('2d');
      g.fillStyle = '#fff';
      g.beginPath(); g.arc(16, 16, 14, 0, Math.PI * 2); g.fill();
      this._dotTex = new THREE.CanvasTexture(c);
    }
    return this._dotTex;
  }

  _updatePath(e) {
    const pts = [toV3(e.data.x, e.data.z, 0.15), ...e.data.path.map(([x, z]) => toV3(x, z, 0.15))];
    e.path.geometry.setFromPoints(pts);
    const c = LEVEL_COLOR[e.data.level];
    e.path.material.color.setHex(c);
    e.dots.material.color.setHex(c);
  }

  _removeEntity(e, replacing = false) {
    this.scene.remove(e.model, e.path, e.dots);
    e.path.geometry.dispose();
    this.entities.delete(e.id);
    if (!replacing && this.selectedId === e.id) this.select(null);
  }

  /** Floating text label (sprite) above an object, e.g. "auto-rickshaw" or "bike ×3". */
  _label(o) {
    const txt = o.riders >= 2 ? `${o.cls} ×${o.riders}` : o.cls;
    const violation = o.riders >= 3;
    const c = document.createElement('canvas');
    c.width = 256; c.height = 64;
    const g = c.getContext('2d');
    g.font = '600 30px "Segoe UI", system-ui, sans-serif';
    const w = Math.min(g.measureText(txt).width + 28, 256);
    g.fillStyle = violation ? 'rgba(120,40,160,0.92)' : 'rgba(11,13,16,0.78)';
    g.beginPath(); g.roundRect((256 - w) / 2, 8, w, 48, 14); g.fill();
    g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(txt, 128, 33);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
    s.scale.set(3.2, 0.8, 1);
    s.position.y = o.cls === 'bus' || o.cls === 'truck' ? 4.3 : 2.6;
    s.renderOrder = 10;
    s.raycast = () => {};       // labels shouldn't steal clicks
    return s;
  }

  select(id) {
    this.selectedId = id;
    this.onSelect(id);
  }

  _pick(ev) {
    if (this.view === 'orbit' && ev.detail === 0) return;
    const r = this.renderer.domElement.getBoundingClientRect();
    const p = new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(p, this.camera);
    const hits = this.raycaster.intersectObjects([...this.entities.values()].map((e) => e.model), true);
    this.select(hits.length ? hits[0].object.userData.id : null);
  }

  // ---- per-frame animation -------------------------------------------------
  tick(dt, time) {
    const k = 1 - Math.exp(-dt * 8);   // frame-rate independent smoothing
    const fieldSources = [];
    const now = performance.now();
    const tailBase = this.env.tailBase ?? 0.35;

    for (const e of [...this.entities.values()]) {
      // fade in when new, fade out when lost, then remove
      const gone = e.missing && now - e.lastSeen > 250;
      e.fade = Math.max(0, Math.min(1, e.fade + (gone ? -dt / 0.45 : dt / 0.3)));
      if (gone && e.fade <= 0) { this._removeEntity(e); continue; }
      this._setOpacity(e, e.fade);

      e.model.position.lerp(e.target, k);
      e.model.rotation.y += wrapAngle(-e.yaw - e.model.rotation.y) * (1 - Math.exp(-dt * 5));

      const d = e.data;
      const sel = e.id === this.selectedId;
      const lead = e.id === this.leadId;
      // ground speed -> wheel spin, brake lights from deceleration / standing in traffic
      const speed = Math.hypot(d.vx_abs ?? 0, d.vz_abs ?? 0);
      e.accel += (((speed - e.absSpeed) / Math.max(dt, 1e-3)) - e.accel) * (1 - Math.exp(-dt * 3));
      e.absSpeed += (speed - e.absSpeed) * (1 - Math.exp(-dt * 6));
      for (const w of e.model.userData.wheels || []) w.rotation.x -= (e.absSpeed * dt) / (w.userData.r || 0.3);
      const braking = d.state === 'stopped' || e.accel < -1.2;
      if (e.model.userData.tail) e.model.userData.tail.emissiveIntensity = braking ? 2.6 : tailBase;

      // colour: risk > selection > lead > parked
      const body = e.model.userData.body;
      if (body && e.baseColor) {
        const parked = d.state === 'parked';
        body.color.copy(e.baseColor).multiplyScalar(parked ? 0.7 : 1);
        const glow = d.level === 'danger' ? 0x7a1214 : d.level === 'caution' ? 0x4a3006 : sel ? 0x0d2a55 : lead ? 0x123c8c : 0x000000;
        body.emissive?.setHex(glow);
      }
      const hazard = d.level !== 'safe' || d.riders >= 3;
      e.ring.visible = sel || hazard;
      e.ring.material.color.setHex(d.riders >= 3 ? 0xb05cff : sel && !hazard ? 0x3e8bff : LEVEL_COLOR[d.level]);
      e.ring.material.opacity = (e.missing ? 0.3 : 0.85) * e.fade;
      e.ring.rotation.y = 0;
      const pulse = sel ? 1 + Math.sin(time * 6) * 0.06 : 1;
      e.ring.scale.x = e.ring.scale.z = (Math.max(e.model.userData.length || 1, e.model.userData.width || 1) * 0.55 + 0.3) * pulse;
      e.path.visible = e.dots.visible = this.showPaths && e.fade > 0.5;
      const label = e.model.userData.label;
      if (label) label.visible = (this.showLabels || sel || d.riders >= 3) && -e.model.position.z < 50;

      const p = e.model.position;
      fieldSources.push({ x: p.x, z: -p.z, vx: d.vx, vz: d.vz, risk: d.risk });
    }
    fieldSources.sort((a, b) => b.risk - a.risk);
    this.riskField.update(fieldSources, time);

    // our own motion: road scrolls and wheels spin only when WE move
    this.egoSpeed += ((this.egoState.speed || 0) - this.egoSpeed) * (1 - Math.exp(-dt * 3));
    this.roadTex.offset.y = (this.roadTex.offset.y + (this.egoSpeed * dt) / 22) % 1;
    for (const w of this.ego.userData.wheels) w.rotation.x -= (this.egoSpeed * dt) / w.userData.r;
    this._bendRoad(dt);
    this.env.tick(dt, this.egoSpeed);

    this._updateCamera(dt);
    this.renderer.render(this.scene, this.camera);
  }

  /** Bend the road mesh along a circular arc: x(d) = curvature * d^2 / 2. */
  _bendRoad(dt) {
    const target = this.curvTarget || 0;
    const next = this.curv + (target - this.curv) * (1 - Math.exp(-dt * 2));
    if (Math.abs(next - this.curv) < 1e-6 && this._bent) return;
    this.curv = next;
    this._bent = true;
    const pos = this.road.geometry.attributes.position;
    const a = pos.array, b = this.roadBase;
    for (let i = 0; i < a.length; i += 3) {
      const ahead = Math.max(-b[i + 2], 0);
      a[i] = b[i] + this.curv * ahead * ahead / 2;
    }
    pos.needsUpdate = true;
    this.road.geometry.computeBoundingSphere();
  }

  _updateCamera(dt) {
    if (this.view === 'orbit') { this.controls.update(); return; }
    let pos, look;
    const sel = this.selectedId != null && this.entities.get(this.selectedId);
    if (this.view === 'top') {
      pos = new THREE.Vector3(0, 58, -19); look = new THREE.Vector3(0, 0, -20);
    } else {
      // low chase camera behind our car, looking down the road
      pos = new THREE.Vector3(0, 7.2, 15.5); look = new THREE.Vector3(0, 0, -16);
      look.x += this.curv * 18 * 18 / 2 * 0.6;     // glance into the bend
      if (sel) look.lerp(sel.model.position, 0.35);   // gently glance toward the inspected object
    }
    const k = 1 - Math.exp(-dt * 4);
    this.camera.position.lerp(pos, k);
    this._look = (this._look || look.clone()).lerp(look, k);
    if (this.view === 'top') this.camera.up.set(0, 0, -1); else this.camera.up.set(0, 1, 0);
    this.camera.lookAt(this._look);
  }
}
