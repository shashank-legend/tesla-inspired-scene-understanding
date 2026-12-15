// Projective texture mapping: paint the LIVE camera image onto the 3D road.
//
// For every pixel of the road plane we know its road coordinates (X, Z). Using the same
// pinhole camera model as the backend, we ask "where would this road point appear in the
// dashcam image?":
//        u = cx + f * X / Z            v = v_horizon + f * h / Z
// and sample the video frame there. This is inverse perspective mapping (IPM): seen from
// the top camera it becomes a true bird's-eye view, the technique used by parking-assist
// and lane-keeping systems. Anything that is NOT flat (cars, poles) gets stretched,
// which is a nice visual proof of the flat-road assumption.
import * as THREE from 'three';

const vertexShader = /* glsl */ `
  varying vec2 vRoad;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vRoad = vec2(wp.x, -wp.z);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const fragmentShader = /* glsl */ `
  uniform sampler2D uTex;
  uniform float uF, uCx, uHy, uW, uH, uCamH, uBottom, uOpacity, uFar;
  varying vec2 vRoad;
  void main() {
    float X = vRoad.x, Z = vRoad.y;
    if (Z < 1.0) discard;
    float u = uCx + uF * X / Z;
    float v = uHy + uF * uCamH / Z;
    if (u < 0.0 || u > uW || v > uBottom || v < uHy + 2.0) discard;
    vec4 col = texture2D(uTex, vec2(u / uW, 1.0 - v / uH));
    float fade = 1.0 - smoothstep(uFar * 0.6, uFar, Z);
    gl_FragColor = vec4(col.rgb, uOpacity * fade);
    #include <colorspace_fragment>
  }
`;

export function createCameraProjection(imgEl) {
  // Copy each decoded frame into an offscreen canvas at its native size. (Using the <img>
  // element directly breaks when its on-screen size differs from the image size.)
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  let tex = null;
  let ready = false;
  const makeTex = () => {
    tex?.dispose();
    tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    uniforms.uTex.value = tex;
  };
  imgEl.addEventListener('load', () => {
    const { naturalWidth: w, naturalHeight: h } = imgEl;
    if (!w) return;
    if (canvas.width !== w || canvas.height !== h || !tex) {
      canvas.width = w; canvas.height = h;
      makeTex();
    }
    ctx.drawImage(imgEl, 0, 0);
    tex.needsUpdate = true;
    ready = true;
  });

  const uniforms = {
    uTex: { value: null }, uF: { value: 1 }, uCx: { value: 0 }, uHy: { value: 0 }, uW: { value: 1 },
    uH: { value: 1 }, uCamH: { value: 1.3 }, uBottom: { value: 1 }, uOpacity: { value: 0.95 }, uFar: { value: 70 },
  };
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(44, 80).rotateX(-Math.PI / 2),
    new THREE.ShaderMaterial({ uniforms, vertexShader, fragmentShader, transparent: true, depthWrite: false }),
  );
  mesh.position.set(0, 0.015, -40);
  mesh.renderOrder = 1;
  mesh.visible = false;

  return {
    mesh,
    enabled: false,
    /** camera: the `camera` block of a scene message (null in simulation). */
    update(camera) {
      if (!camera) { mesh.visible = false; return; }
      uniforms.uF.value = camera.f; uniforms.uCx.value = camera.cx;
      uniforms.uHy.value = camera.horizon_y; uniforms.uW.value = camera.w; uniforms.uH.value = camera.h;
      uniforms.uCamH.value = camera.height_m; uniforms.uBottom.value = camera.bottom_y;
      mesh.visible = this.enabled && ready;
    },
  };
}
