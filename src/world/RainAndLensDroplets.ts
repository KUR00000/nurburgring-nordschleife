import * as THREE from 'three/webgpu';
import {
  attribute,
  clamp,
  dot,
  float,
  floor,
  Fn,
  fract,
  mix,
  mod,
  positionLocal,
  pow,
  screenUV,
  sin,
  smoothstep,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  rainIntensityUniform,
  vehicleSpeedUniform,
  windTime,
} from './tslShared';

const RAIN_COUNT = 5500;
const BOX_W = 46.0;
const BOX_H = 26.0;
const BOX_D = 54.0;

/**
 * Feature #11a: 3D GPU-Wrapped Falling Eifel Rain Streaks (WebGPU & WebGL2 safe)
 * Following the camera cleanly inside a 46×26×54m wind-slanted rain volume with
 * speed-reactive streak stretching & OIT-compatible `NormalBlending`.
 */
export class RainField {
  public readonly mesh: THREE.InstancedMesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.MeshBasicNodeMaterial;

  constructor() {
    this.geometry = new THREE.PlaneGeometry(0.018, 0.92);
    const seedAttr = new Float32Array(RAIN_COUNT * 4);
    let s = 88213;
    const rand = () => {
      s = (s * 16807) % 2147483647;
      return (s - 1) / 2147483646;
    };
    for (let i = 0; i < RAIN_COUNT; i++) {
      seedAttr[i * 4] = rand();
      seedAttr[i * 4 + 1] = rand();
      seedAttr[i * 4 + 2] = rand();
      seedAttr[i * 4 + 3] = 0.65 + rand() * 0.7;
    }
    this.geometry.setAttribute('aRainSeed', new THREE.InstancedBufferAttribute(seedAttr, 4));

    const aSeed = attribute('aRainSeed', 'vec4');
    const fallSpeed = float(21.0).mul(aSeed.w);
    const rx = mod(aSeed.x.mul(BOX_W).add(windTime.mul(3.2)), float(BOX_W)).sub(BOX_W * 0.5);
    const ry = float(BOX_H * 0.5).sub(mod(aSeed.y.mul(BOX_H).add(windTime.mul(fallSpeed)), float(BOX_H)));
    const rz = mod(aSeed.z.mul(BOX_D).add(windTime.mul(vehicleSpeedUniform.mul(0.55))), float(BOX_D)).sub(BOX_D * 0.5);

    const stretch = float(1.0).add(vehicleSpeedUniform.mul(0.018));
    const localP = vec3(
      positionLocal.x,
      positionLocal.y.mul(stretch),
      positionLocal.z,
    );
    // Subtle wind-slant shear along X
    const slanted = vec3(localP.x.add(localP.y.mul(-0.14)), localP.y, localP.z);

    this.material = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.DoubleSide,
    });
    this.material.positionNode = slanted.add(vec3(rx, ry, rz));
    this.material.colorNode = vec3(0.84, 0.90, 0.97);
    this.material.opacityNode = rainIntensityUniform.mul(0.42).mul(
      smoothstep(float(0.0), float(0.2), aSeed.w),
    );

    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, RAIN_COUNT);
    this.mesh.name = 'eifel_3d_rain_streaks';
    this.mesh.frustumCulled = false;
    const identity = new THREE.Matrix4();
    for (let i = 0; i < RAIN_COUNT; i++) this.mesh.setMatrixAt(i, identity);
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.visible = false;
  }

  public update(cameraPos: THREE.Vector3): void {
    const active = rainIntensityUniform.value > 0.02;
    this.mesh.visible = active;
    if (active) {
      this.mesh.position.set(cameraPos.x, cameraPos.y + 3.0, cameraPos.z);
    }
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}

/**
 * Feature #11b: Pure TSL Screen-Space Refractive Camera-Lens / Windshield Raindrops!
 * Generates 2 layers of animated water beads sliding down with gravity + tiny inverted
 * lens refractions distorting the live HDR scene texture inside each droplet.
 */
export function applyLensRaindrops(
  sceneTexNode: ReturnType<typeof THREE.TextureNode.prototype.sample> extends never ? never : any,
  rainNode: THREE.Node<'float'>,
): THREE.Node<'vec4'> {
  return Fn(() => {
    const baseUV = screenUV;
    const baseCol = sceneTexNode.sample(baseUV);

    // Layer 1: large gravity-sliding droplets
    const grid1 = vec2(12.0, 7.0);
    const uv1 = baseUV.mul(grid1);
    const id1 = floor(uv1);
    const f1 = fract(uv1).sub(0.5);
    const rnd1 = fract(sin(dot(id1, vec2(127.1, 311.7))).mul(43758.5453));
    const speed1 = float(0.14).add(rnd1.mul(0.18));
    const slideY = fract(windTime.mul(speed1).add(rnd1)).sub(0.5);
    const dropPos1 = vec2(sin(rnd1.mul(40.0)).mul(0.24), slideY.mul(-0.72));
    const delta1 = f1.sub(dropPos1);
    const d1 = delta1.mul(vec2(1.0, 1.35)).length();
    const active1 = smoothstep(float(0.12), float(0.65), rainNode).mul(
      smoothstep(float(0.28), float(0.95), rnd1),
    );
    const mask1 = float(1.0).sub(smoothstep(float(0.08), float(0.20), d1)).mul(active1);

    // Layer 2: fine clinging rain mist beads
    const grid2 = vec2(26.0, 15.0);
    const uv2 = baseUV.mul(grid2);
    const id2 = floor(uv2);
    const f2 = fract(uv2).sub(0.5);
    const rnd2 = fract(sin(dot(id2, vec2(269.5, 183.3))).mul(24634.6345));
    const delta2 = f2.sub(vec2(sin(rnd2.mul(31.0)).mul(0.26), sin(rnd2.mul(63.0)).mul(0.26)));
    const d2 = delta2.length();
    const active2 = smoothstep(float(0.08), float(0.45), rainNode).mul(
      smoothstep(float(0.42), float(0.98), rnd2),
    );
    const mask2 = float(1.0).sub(smoothstep(float(0.05), float(0.14), d2)).mul(active2);

    const dropOffset = delta1.mul(mask1).mul(-0.085).add(delta2.mul(mask2).mul(-0.045));
    const refrUV = clamp(baseUV.add(dropOffset.mul(rainNode)), vec2(0.002), vec2(0.998));
    const refrCol = sceneTexNode.sample(refrUV);

    const dropMask = clamp(mask1.add(mask2), float(0.0), float(1.0));
    const rimSpec = pow(
      clamp(delta1.y.negate().mul(5.0).add(0.4), float(0.0), float(1.0)),
      float(3.0),
    ).mul(mask1).mul(0.55);

    const outRgb = mix(baseCol.rgb, refrCol.rgb.mul(1.08), dropMask).add(vec3(0.85, 0.92, 1.0).mul(rimSpec));
    return vec4(outRgb, baseCol.a);
  })();
}
