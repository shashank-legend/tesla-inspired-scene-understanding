// Predictive risk field: a GPU shader that paints a "danger heatmap" on the road.
//
// Every tracked object contributes an anisotropic Gaussian blob:
//   * its centre is pushed forward along the object's velocity (where it WILL be),
//   * it is stretched along the direction of motion (faster = longer smear),
//   * its strength is the object's risk score from the backend.
// The fragment shader evaluates the sum for every pixel of the road in parallel.
import * as THREE from 'three';

export const MAX_SOURCES = 32;

const vertexShader = /* glsl */ `
  varying vec2 vWorld;           // road coordinates: x = right, y = metres ahead
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorld = vec2(wp.x, -wp.z);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const fragmentShader = /* glsl */ `
  #define MAX_SOURCES ${MAX_SOURCES}
  uniform vec4  uSrc[MAX_SOURCES];   // x, z, vx, vz
  uniform float uRisk[MAX_SOURCES];
  uniform int   uCount;
  uniform float uTime;
  uniform float uLead;               // seconds of motion to look ahead
  varying vec2 vWorld;

  void main() {
    float field = 0.0;
    for (int i = 0; i < MAX_SOURCES; i++) {
      if (i >= uCount) break;
      vec2 pos = uSrc[i].xy;
      vec2 vel = uSrc[i].zw;
      float speed = length(vel);
      vec2 dir = speed > 0.3 ? vel / speed : vec2(0.0, 1.0);
      vec2 nrm = vec2(-dir.y, dir.x);

      vec2 c = pos + vel * uLead * 0.5;          // centre shifted toward the future
      vec2 d = vWorld - c;
      float along = dot(d, dir);
      float perp  = dot(d, nrm);
      float sA = 1.8 + speed * uLead * 0.6;      // stretch along motion
      float sP = 1.2;
      float g = exp(-0.5 * (along * along / (sA * sA) + perp * perp / (sP * sP)));
      field = max(field, g * uRisk[i]);          // max keeps blobs readable
    }

    // colour ramp: transparent -> amber -> red
    vec3 amber = vec3(1.0, 0.69, 0.13);
    vec3 red   = vec3(1.0, 0.24, 0.25);
    vec3 col = mix(amber, red, smoothstep(0.35, 0.75, field));

    // animated iso-contours give a "scanning sensor" look and show the gradient
    float rings = smoothstep(0.92, 1.0, fract(field * 7.0 - uTime * 0.8)) * step(0.08, field);

    float a = smoothstep(0.04, 0.6, field) * 0.75 + rings * 0.35;
    if (a < 0.01) discard;
    gl_FragColor = vec4(col + rings * 0.3, a);
  }
`;

export function createRiskField() {
  const uniforms = {
    uSrc: { value: Array.from({ length: MAX_SOURCES }, () => new THREE.Vector4()) },
    uRisk: { value: new Float32Array(MAX_SOURCES) },
    uCount: { value: 0 },
    uTime: { value: 0 },
    uLead: { value: 1.5 },
  };
  const mat = new THREE.ShaderMaterial({
    uniforms, vertexShader, fragmentShader,
    transparent: true, depthWrite: false, blending: THREE.NormalBlending,
  });
  const geo = new THREE.PlaneGeometry(40, 110, 1, 1);
  geo.rotateX(-Math.PI / 2);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.set(0, 0.03, -45);   // covers z (ahead) from -10 to 100 m
  mesh.renderOrder = 2;

  return {
    mesh,
    /** entities: [{x, z, vx, vz, risk}] in road coordinates (already smoothed). */
    update(entities, time) {
      const n = Math.min(entities.length, MAX_SOURCES);
      for (let i = 0; i < n; i++) {
        const e = entities[i];
        uniforms.uSrc.value[i].set(e.x, e.z, e.vx, e.vz);
        uniforms.uRisk.value[i] = e.risk;
      }
      uniforms.uCount.value = n;
      uniforms.uTime.value = time;
    },
  };
}
