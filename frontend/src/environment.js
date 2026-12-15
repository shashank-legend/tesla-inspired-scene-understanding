// Environment simulation: day / night / rain / fog.
// Visual side: lighting, fog, headlights, tail lights, a GPU-animated rain particle system,
// wet-road material. Reasoning side: the same mode is sent to the backend, which scales
// the risk thresholds (longer stopping distances -> earlier warnings).
import * as THREE from 'three';

const MODES = {
  day:   { bg: 0x0d1014, fog: [45, 110], hemi: 1.1, sun: 1.6, sunColor: 0xffffff, tail: 0.4, beams: 0, rain: false, wet: false },
  night: { bg: 0x04060a, fog: [35, 95],  hemi: 0.12, sun: 0.12, sunColor: 0x8aa4ff, tail: 4.0, beams: 1, rain: false, wet: false },
  rain:  { bg: 0x161b22, fog: [18, 75

    
  ],  hemi: 0.55, sun: 0.5, sunColor: 0xbfd0ff, tail: 2.0, beams: 0.6, rain: true, wet: true },
  fog:   { bg: 0x7c838d, fog: [6, 48],   hemi: 0.9, sun: 0.5, sunColor: 0xffffff, tail: 2.5, beams: 0.5, rain: false, wet: false },
};

export class Environment {
  constructor(world) {
    this.w = world;
    this.mode = 'day';
    this.tailBase = 0.4;     // each vehicle's tail lights read this in world.tick

    // ego headlights
    this.beams = [-0.7, 0.7].map((x) => {
      const s = new THREE.SpotLight(0xfff4e0, 0, 70, 0.38, 0.6, 1.2);
      s.position.set(x, 0.9, -2.3);
      s.target.position.set(x * 3, 0, -30);
      world.scene.add(s, s.target);
      return s;
    });

    // rain: 3000 short line segments, recycled when they hit the road
    const N = 3000;
    this.N = N;
    const pos = new Float32Array(N * 6);
    for (let i = 0; i < N; i++) this._resetDrop(pos, i, Math.random() * 22);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    this.rain = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color: 0xaac4e8, transparent: true, opacity: 0.45 }));
    this.rain.frustumCulled = false;
    this.rain.visible = false;
    world.scene.add(this.rain);
  }

  _resetDrop(p, i, y) {
    const x = (Math.random() - 0.5) * 50, z = 15 - Math.random() * 100;
    p.set([x, y, z, x - 0.05, y + 0.7, z + 0.15], i * 6);
  }

  set(mode) {
    const m = MODES[mode] || MODES.day;
    this.mode = mode;
    const { scene, hemi, sun, roadMat } = this.w;
    scene.background.setHex(m.bg);
    scene.fog.color.setHex(m.bg);
    [scene.fog.near, scene.fog.far] = m.fog;
    hemi.intensity = m.hemi;
    sun.intensity = m.sun;
    sun.color.setHex(m.sunColor);
    this.tailBase = m.tail;
    this.beams.forEach((b) => (b.intensity = m.beams * 60));
    this.rain.visible = m.rain;
    roadMat.roughness = m.wet ? 0.3 : 0.95;
    roadMat.metalness = m.wet ? 0.35 : 0.0;
  }

  tick(dt, egoSpeed = 0) {
    if (!this.rain.visible) return;
    const attr = this.rain.geometry.attributes.position;
    const p = attr.array;
    // drops fall, and stream toward the car only as fast as we actually drive into them
    const fall = 22 * dt, drift = egoSpeed * dt;
    for (let i = 0; i < this.N; i++) {
      const o = i * 6;
      p[o + 1] -= fall; p[o + 4] -= fall; p[o + 2] += drift; p[o + 5] += drift;
      if (p[o + 1] < 0 || p[o + 2] > 15) this._resetDrop(p, i, 18 + Math.random() * 4);
    }
    attr.needsUpdate = true;
  }
}
