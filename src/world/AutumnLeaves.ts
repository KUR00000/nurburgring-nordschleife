import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  Discard,
  dot,
  float,
  fract,
  max,
  mix,
  normalize,
  positionLocal,
  pow,
  sin,
  smoothstep,
  uv,
  vec3,
} from 'three/tsl';
import { seededRandom } from '../road/spline';
import { sunDirUniform, windTime } from './tslShared';

const LEAF_COUNT = 320;
const BOX_W = 54;
const BOX_H = 9;
const BOX_D = 72;

/**
 * Pure TSL swirling golden larch needles & autumn birch leaves drifting across the
 * road vortex. Wrapped modulo around `cameraPosition` on the GPU with full 3D
 * tumbling rotation and zero per-frame CPU updates (1 draw call).
 */
export class AutumnLeaves {
  public readonly mesh: THREE.InstancedMesh;
  private readonly geometry: THREE.PlaneGeometry;
  private readonly material: THREE.MeshBasicNodeMaterial;

  constructor() {
    // Small tapered base quad oriented horizontally; sculpted into a leaf in fragment TSL
    this.geometry = new THREE.PlaneGeometry(0.11, 0.055, 1, 1);

    const rand = seededRandom(6123);
    const seedPos = new Float32Array(LEAF_COUNT * 3);
    const seedMeta = new Float32Array(LEAF_COUNT * 4); // scale, phase, spinSpeed, tint

    for (let i = 0; i < LEAF_COUNT; i++) {
      seedPos[i * 3] = rand() * BOX_W;
      seedPos[i * 3 + 1] = rand() * BOX_H;
      seedPos[i * 3 + 2] = rand() * BOX_D;
      seedMeta[i * 4] = 0.72 + rand() * 0.95; // scale
      seedMeta[i * 4 + 1] = rand() * 100.0; // phase
      seedMeta[i * 4 + 2] = (rand() > 0.5 ? 1 : -1) * (1.4 + rand() * 2.4); // spinSpeed
      seedMeta[i * 4 + 3] = rand(); // tint
    }

    this.geometry.setAttribute('aSeedPos', new THREE.InstancedBufferAttribute(seedPos, 3));
    this.geometry.setAttribute('aSeedMeta', new THREE.InstancedBufferAttribute(seedMeta, 4));

    const aSeedPos = attribute('aSeedPos', 'vec3');
    const aSeedMeta = attribute('aSeedMeta', 'vec4');
    const leafScale = aSeedMeta.x;
    const phase = aSeedMeta.y;
    const spinSpeed = aSeedMeta.z;
    const tint = aSeedMeta.w;

    // Swirling horizontal breeze + gentle fluttering descent wrapped around camera
    const drift = vec3(
      windTime.mul(1.65).add(sin(windTime.mul(0.85).add(phase)).mul(1.8)),
      windTime.mul(-0.68).add(sin(windTime.mul(1.9).add(phase.mul(1.4))).mul(0.32)),
      windTime.mul(0.42).add(cos(windTime.mul(0.72).add(phase.mul(0.9))).mul(1.4)),
    );
    const boxSize = vec3(BOX_W, BOX_H, BOX_D);
    const rel = fract(aSeedPos.add(drift).sub(cameraPosition).div(boxSize))
      .sub(0.5)
      .mul(boxSize);
    const centerWorld = cameraPosition.add(rel).add(vec3(0.0, 1.6, 0.0));

    // Full 3D tumbling rotation (yaw + pitch + flutter roll) in TSL
    const p = positionLocal.mul(leafScale);
    const yaw = windTime.mul(spinSpeed.mul(0.85)).add(phase);
    const pitch = windTime.mul(spinSpeed.mul(1.15)).add(phase.mul(1.7));
    const roll = sin(windTime.mul(2.6).add(phase.mul(2.3))).mul(0.75);

    const cy = cos(yaw);
    const sy = sin(yaw);
    const cp = cos(pitch);
    const sp = sin(pitch);
    const cr = cos(roll);
    const sr = sin(roll);

    // Rotate around Z (roll)
    const rx1 = p.x.mul(cr).sub(p.y.mul(sr));
    const ry1 = p.x.mul(sr).add(p.y.mul(cr));
    const rz1 = p.z;
    // Rotate around X (pitch)
    const rx2 = rx1;
    const ry2 = ry1.mul(cp).sub(rz1.mul(sp));
    const rz2 = ry1.mul(sp).add(rz1.mul(cp));
    // Rotate around Y (yaw)
    const rotated = vec3(
      rx2.mul(cy).add(rz2.mul(sy)),
      ry2,
      rx2.mul(sy).negate().add(rz2.mul(cy)),
    );

    const worldPos = centerWorld.add(rotated);

    // Procedural tapered leaf silhouette & central vein shading
    const uCentered = uv().sub(0.5).mul(2.0); // [-1, 1]
    const ax = abs(uCentered.x);
    const ay = abs(uCentered.y);
    const halfWidth = clamp(float(1.0).sub(ax.mul(ax)), float(0.0), float(1.0)).mul(0.92);
    const edgeMask = smoothstep(halfWidth, halfWidth.sub(0.24), ay);
    Discard(edgeMask.lessThan(0.18));

    const vein = smoothstep(float(0.0), float(0.18), ay);
    const baseColor = mix(vec3(0.88, 0.44, 0.10), vec3(1.25, 0.84, 0.22), tint);
    const veinedColor = baseColor.mul(mix(float(0.72), float(1.08), vein));

    // Smooth near/far fade so leaves never pop right into the lens
    const camDist = rel.length();
    const distFade = smoothstep(float(2.5), float(5.5), camDist).mul(
      float(1.0).sub(smoothstep(float(26.0), float(38.0), camDist)),
    );

    // Golden Hour backlit translucency
    const viewDir = normalize(rel);
    const backlit = pow(max(float(0.0), dot(viewDir, sunDirUniform)), float(2.2)).mul(0.85);
    const finalColor = veinedColor.mul(float(0.85).add(backlit));

    this.material = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.material.positionNode = worldPos;
    this.material.colorNode = finalColor;
    this.material.opacityNode = edgeMask.mul(distFade).mul(0.92);

    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, LEAF_COUNT);
    this.mesh.name = 'swirling_autumn_leaves';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;

    const id = new THREE.Matrix4();
    for (let i = 0; i < LEAF_COUNT; i++) this.mesh.setMatrixAt(i, id);
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
