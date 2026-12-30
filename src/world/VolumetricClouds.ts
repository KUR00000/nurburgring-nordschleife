import * as THREE from 'three/webgpu';
import {
  cameraPosition,
  clamp,
  dot,
  exp,
  float,
  floor,
  Fn,
  fract,
  If,
  Loop,
  max,
  mix,
  normalize,
  positionWorld,
  pow,
  sin,
  smoothstep,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { sunDirUniform, windTime } from './tslShared';

function hash2(p: THREE.Node<'vec2'>): THREE.Node<'float'> {
  return fract(sin(dot(p, vec2(127.1, 311.7))).mul(43758.5453123));
}

function noise2(p: THREE.Node<'vec2'>): THREE.Node<'float'> {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(float(3.0).sub(f.mul(2.0)));
  const a = hash2(i);
  const b = hash2(i.add(vec2(1.0, 0.0)));
  const c = hash2(i.add(vec2(0.0, 1.0)));
  const d = hash2(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/**
 * 2-octave drifting cumulus density slice evaluated inside the cloud altitude slab [420, 980].
 */
function sampleCloudDensity(pos: THREE.Node<'vec3'>): THREE.Node<'float'> {
  const drift = vec2(windTime.mul(10.5), windTime.mul(4.2));
  const p = pos.xz.add(drift).mul(0.00058);
  const n1 = noise2(p);
  const n2 = noise2(p.mul(2.35).add(vec2(13.7, -7.4)));
  const n3 = noise2(p.mul(4.9).sub(vec2(4.2, 19.1)));
  const fbm = n1.mul(0.56).add(n2.mul(0.30)).add(n3.mul(0.14));

  // Soft vertical cloud profile: flat cumulus bottom, billowy upper domes
  const hNorm = clamp(pos.y.sub(420.0).div(560.0), float(0.0), float(1.0));
  const bottomFade = smoothstep(float(0.0), float(0.22), hNorm);
  const topFade = float(1.0).sub(smoothstep(float(0.45), float(1.0), hNorm));
  const heightProfile = bottomFade.mul(topFade);

  // Coverage ~0.46 leaves rich indigo-gold sky visible between dramatic sunlit cumulus banks
  return smoothstep(float(0.46), float(0.78), fbm).mul(heightProfile);
}

/**
 * Pure TSL 12-step Raymarched 3D Volumetric Cloud Canopy (Golden Hour alpine cumulus):
 *  - Intersects view ray with altitude slab `[y = 420, y = 980]`
 *  - Beer-Lambert transmittance + 1-tap directional sun self-shadow
 *  - Henyey-Greenstein-style golden silver-lining forward scattering
 *  - Soft horizon fade so clouds blend seamlessly into the aerial perspective sky
 */
export class VolumetricClouds {
  public readonly mesh: THREE.Mesh;
  private readonly geometry: THREE.SphereGeometry;
  private readonly material: THREE.MeshBasicNodeMaterial;

  constructor() {
    this.geometry = new THREE.SphereGeometry(2600, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.46);

    const cloudFn = Fn(() => {
      const dir = normalize(positionWorld.sub(cameraPosition));
      const result = vec4(0.0, 0.0, 0.0, 0.0).toVar();

      If(dir.y.greaterThan(0.03), () => {
        const invY = float(1.0).div(dir.y.max(0.03));
        const tEnter = max(float(0.0), float(420.0).sub(cameraPosition.y).mul(invY));
        const tExit = float(980.0).sub(cameraPosition.y).mul(invY).min(float(5400.0));

        If(tExit.greaterThan(tEnter), () => {
          const steps = 12;
          const stepLen = tExit.sub(tEnter).div(float(steps));
          const jitter = hash2(dir.xz.mul(417.3));
          const t = tEnter.add(stepLen.mul(jitter)).toVar();

          const transmittance = float(1.0).toVar();
          const lightAccum = vec3(0.0).toVar();

          const sunAlign = max(float(0.0), dot(dir, sunDirUniform));
          const silverLining = pow(sunAlign, float(6.0)).mul(1.35).add(pow(sunAlign, float(2.0)).mul(0.28));
          const sunColor = mix(vec3(1.55, 0.94, 0.52), vec3(2.15, 1.38, 0.72), sunAlign);
          const bellyColor = vec3(0.28, 0.34, 0.48);

          Loop(steps, () => {
            const p = cameraPosition.add(dir.mul(t));
            const dens = sampleCloudDensity(p);

            If(dens.greaterThan(0.008), () => {
              // 1-tap directional sun self-shadow sample toward low Golden Hour sun
              const sunSample = sampleCloudDensity(p.add(sunDirUniform.mul(135.0)));
              const shadowTrans = exp(sunSample.negate().mul(2.15));
              const col = mix(bellyColor, sunColor, clamp(shadowTrans.add(silverLining.mul(0.45)), float(0.0), float(1.0)));

              const stepAlpha = float(1.0).sub(exp(dens.negate().mul(0.32).mul(stepLen.mul(0.012))));
              lightAccum.addAssign(col.mul(transmittance).mul(stepAlpha));
              transmittance.mulAssign(float(1.0).sub(stepAlpha));
            });

            t.addAssign(stepLen);
          });

          const horizonFade = smoothstep(float(0.03), float(0.20), dir.y);
          const alpha = clamp(float(1.0).sub(transmittance), float(0.0), float(0.92)).mul(horizonFade);
          const finalRgb = lightAccum.div(alpha.max(0.001));
          result.assign(vec4(finalRgb, alpha));
        });
      });

      return result;
    });

    const cOut = cloudFn();
    this.material = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.BackSide,
      fog: false,
    });
    this.material.colorNode = cOut.rgb;
    this.material.opacityNode = cOut.a;

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.name = 'volumetric_clouds_3d';
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -1;
  }

  public update(playerPos: THREE.Vector3): void {
    this.mesh.position.set(playerPos.x, 0, playerPos.z);
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
