import * as THREE from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  cameraWorldMatrix,
  clamp,
  cos,
  dot,
  float,
  fract,
  length,
  mix,
  normalize,
  positionLocal,
  pow,
  sin,
  smoothstep,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { seededRandom } from '../road/spline';
import { sunDirUniform, windTime } from './tslShared';

const MOTE_COUNT = 850;
const BOX_W = 68;
const BOX_H = 14;
const BOX_D = 88;

/**
 * Pure TSL sunlit Golden Hour pollen / dust motes drifting softly through the
 * low-angle sunbeams along the road ribbon. Wrapped modulo around `cameraPosition`
 * entirely on the GPU with zero per-frame CPU updates!
 */
export class DustMotes {
  public readonly mesh: THREE.InstancedMesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.MeshBasicNodeMaterial;

  constructor() {
    this.geometry = new THREE.PlaneGeometry(1, 1);

    const rand = seededRandom(9091);
    const seedPos = new Float32Array(MOTE_COUNT * 3);
    const seedMeta = new Float32Array(MOTE_COUNT * 2); // size, phase
    for (let i = 0; i < MOTE_COUNT; i++) {
      seedPos[i * 3] = rand() * BOX_W;
      seedPos[i * 3 + 1] = rand() * BOX_H;
      seedPos[i * 3 + 2] = rand() * BOX_D;
      seedMeta[i * 2] = 0.025 + rand() * 0.048;
      seedMeta[i * 2 + 1] = rand() * 100.0;
    }

    this.geometry.setAttribute('aSeedPos', new THREE.InstancedBufferAttribute(seedPos, 3));
    this.geometry.setAttribute('aSeedMeta', new THREE.InstancedBufferAttribute(seedMeta, 2));

    const aSeedPos = attribute('aSeedPos', 'vec3');
    const aSeedMeta = attribute('aSeedMeta', 'vec2');
    const size = aSeedMeta.x;
    const phase = aSeedMeta.y;

    // Gentle breeze drift wrapped cleanly in a box centered on the camera
    const drift = vec3(
      windTime.mul(0.85).add(sin(windTime.mul(0.45).add(phase)).mul(1.2)),
      sin(windTime.mul(0.62).add(phase.mul(1.3))).mul(0.65).add(windTime.mul(0.18)),
      cos(windTime.mul(0.51).add(phase.mul(0.8))).mul(0.9),
    );
    const boxSize = vec3(BOX_W, BOX_H, BOX_D);
    const rel = fract(aSeedPos.add(drift).sub(cameraPosition).div(boxSize))
      .sub(0.5)
      .mul(boxSize);
    const centerWorld = cameraPosition.add(rel).add(vec3(0.0, 2.2, 0.0));

    // View-facing billboard offset derived cleanly from `cameraWorldMatrix`
    const camRight = cameraWorldMatrix.mul(vec4(1.0, 0.0, 0.0, 0.0)).xyz;
    const camUp = cameraWorldMatrix.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz;
    const billboardWorld = centerWorld
      .add(camRight.mul(positionLocal.x.mul(size)))
      .add(camUp.mul(positionLocal.y.mul(size)));

    // Soft circular glow + twinkle + Golden Hour forward-scatter shimmer!
    const distFromCenter = length(uv().sub(0.5)).mul(2.0);
    const circle = pow(clamp(float(1.0).sub(distFromCenter), float(0.0), float(1.0)), float(2.4));
    const camDist = rel.length();
    const distFade = smoothstep(float(2.0), float(6.0), camDist).mul(
      float(1.0).sub(smoothstep(float(28.0), float(46.0), camDist)),
    );
    const viewDir = normalize(rel);
    const sunBoost = pow(clamp(dot(viewDir, sunDirUniform), float(0.0), float(1.0)), float(2.2))
      .mul(1.6)
      .add(0.45);
    const twinkle = sin(windTime.mul(2.4).add(phase.mul(3.1))).mul(0.35).add(0.65);

    const alpha = circle.mul(distFade).mul(twinkle).mul(0.42);
    const moteColor = mix(vec3(1.15, 0.80, 0.34), vec3(2.2, 1.35, 0.52), sunBoost.clamp(0.0, 1.0));

    this.material = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.material.positionNode = billboardWorld;
    this.material.colorNode = moteColor.mul(sunBoost);
    this.material.opacityNode = alpha;

    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, MOTE_COUNT);
    this.mesh.name = 'golden_dust_motes';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;

    const id = new THREE.Matrix4();
    for (let i = 0; i < MOTE_COUNT; i++) this.mesh.setMatrixAt(i, id);
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
