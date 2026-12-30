import * as THREE from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  clamp,
  dot,
  float,
  floor,
  fract,
  max,
  mix,
  normalize,
  PI,
  positionWorld,
  pow,
  sin,
  smoothstep,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import { seededRandom } from '../road/spline';
import { softParticles } from 'three/addons/tsl/utils/SoftParticles.js';
import { sunDirUniform, windTime } from './tslShared';

function hash21(p: THREE.Node<'vec2'>): THREE.Node<'float'> {
  return fract(sin(dot(p, vec2(127.1, 311.7))).mul(43758.5453123));
}

function valueNoise2D(p: THREE.Node<'vec2'>): THREE.Node<'float'> {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));

  const a = hash21(i);
  const b = hash21(i.add(vec2(1.0, 0.0)));
  const c = hash21(i.add(vec2(0.0, 1.0)));
  const d = hash21(i.add(vec2(1.0, 1.0)));

  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/**
 * Layered volumetric-style Golden Hour alpine valley mist ribbons anchored between
 * the mid-ground forested ridges and around the base of the Dolomite massif.
 * Single draw call (`InstancedMesh`), pure TSL drifting 2-octave FBM, smooth
 * elliptical edge feathering (zero visible quad borders), and directional Mie scatter.
 */
export class ValleyMist {
  public readonly mesh: THREE.InstancedMesh;
  private readonly geometry: THREE.PlaneGeometry;
  private readonly material: THREE.MeshBasicNodeMaterial;

  constructor() {
    const COUNT = 18;
    this.geometry = new THREE.PlaneGeometry(1, 1, 1, 1);

    const rand = seededRandom(4421);
    const metaData = new Float32Array(COUNT * 4); // phase, speed, opacity, warmth

    const dummy = new THREE.Object3D();
    this.mesh = new THREE.InstancedMesh(this.geometry, undefined as unknown as THREE.Material, COUNT);

    for (let i = 0; i < COUNT; i++) {
      const isDolomiteBand = i >= 12;
      let x: number;
      let y: number;
      let z: number;
      let w: number;
      let h: number;
      let rotY: number;
      let opacity: number;
      let warmth: number;

      if (!isDolomiteBand) {
        // Mid-ground spruce valley ribbons (z = -175 to -560, y = -18 to +42)
        const t = i / 12;
        z = -175 - t * 385 + (rand() - 0.5) * 38;
        x = (rand() - 0.5) * (220 + t * 280) + (i % 2 === 0 ? -45 : 45);
        y = -18 + t * 36 + rand() * 24;
        w = 180 + rand() * 195;
        h = 36 + rand() * 34;
        rotY = (rand() - 0.5) * 0.34;
        opacity = 0.16 + rand() * 0.11;
        warmth = 0.65 + rand() * 0.35;
      } else {
        // Dolomite base ribbons (z = -660 to -820, y = -6 to +68)
        const t = (i - 12) / 6;
        z = -660 - t * 160 + (rand() - 0.5) * 28;
        x = (rand() - 0.5) * 520 + 18;
        y = -6 + rand() * 74;
        w = 260 + rand() * 200;
        h = 50 + rand() * 38;
        rotY = (rand() - 0.5) * 0.24;
        opacity = 0.18 + rand() * 0.12;
        warmth = 0.8 + rand() * 0.2;
      }

      dummy.position.set(x, y, z);
      dummy.rotation.set(0, rotY, 0);
      dummy.scale.set(w, h, 1);
      dummy.updateMatrix();
      this.mesh.setMatrixAt(i, dummy.matrix);

      metaData[i * 4] = rand() * 100.0; // phase
      metaData[i * 4 + 1] = 0.018 + rand() * 0.016; // drift speed
      metaData[i * 4 + 2] = opacity;
      metaData[i * 4 + 3] = warmth;
    }

    this.geometry.setAttribute('aMistMeta', new THREE.InstancedBufferAttribute(metaData, 4));
    this.mesh.instanceMatrix.needsUpdate = true;

    const aMistMeta = attribute('aMistMeta', 'vec4');
    const phase = aMistMeta.x;
    const driftSpeed = aMistMeta.y;
    const baseOpacity = aMistMeta.z;
    const warmth = aMistMeta.w;

    const pUv = uv();
    const drift1 = vec2(windTime.mul(driftSpeed).add(phase), windTime.mul(driftSpeed.mul(0.22)));
    const drift2 = vec2(windTime.mul(driftSpeed.mul(-0.6)).add(phase.mul(1.7)), float(0.0));
    const n1 = valueNoise2D(pUv.mul(vec2(3.6, 2.2)).add(drift1));
    const n2 = valueNoise2D(pUv.mul(vec2(7.4, 4.1)).add(drift2));
    const fbm = n1.mul(0.66).add(n2.mul(0.34));
    const wispy = smoothstep(float(0.22), float(0.84), fbm);

    // Elliptical edge fade guaranteeing zero hard quad edges on every side
    const fadeX = pow(clamp(sin(pUv.x.mul(PI)), float(0.0), float(1.0)), float(1.7));
    const fadeY = pow(clamp(sin(pUv.y.mul(PI)), float(0.0), float(1.0)), float(2.1));
    // Richer mist settling along the lower valley floor, softening upward
    const verticalBias = mix(float(1.18), float(0.42), pUv.y);

    // Golden Hour directional Mie scattering catching low sun across the valley
    const viewDir = normalize(positionWorld.sub(cameraPosition));
    const sunAlign = max(float(0.0), dot(viewDir, sunDirUniform));
    const mie = pow(sunAlign, float(2.4)).mul(warmth).clamp(0.0, 1.0);

    const coolMist = vec3(0.32, 0.39, 0.52);
    const warmMist = vec3(1.22, 0.72, 0.34);
    const mistColor = mix(coolMist, warmMist, mie.mul(0.85).add(0.18));

    const alpha = clamp(
      wispy.mul(fadeX).mul(fadeY).mul(verticalBias).mul(baseOpacity),
      float(0.0),
      float(0.30),
    );

    this.material = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      fog: false,
    });
    this.material.colorNode = mix(mistColor, warmMist, warmth.mul(0.28).mul(mie));
    this.material.opacityNode = softParticles({
      opacity: alpha,
      distance: 42.0,
      contrast: 1.8,
    });

    this.mesh.material = this.material;
    this.mesh.name = 'golden_valley_mist';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 1;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
