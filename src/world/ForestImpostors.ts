import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  cos,
  dot,
  float,
  floor,
  max,
  mix,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  sin,
  texture,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import { sunDirUniform } from './tslShared';

export interface ImpostorTreePlacement {
  x: number;
  y: number;
  z: number;
  height: number;
  width: number;
  yaw: number;
  seed: number;
}

const GRID = 6.0;
const INV_GRID = 1.0 / GRID;

/**
 * Pure TSL 6x6 Hemisphere Octahedral Tree Impostor renderer!
 * Draws thousands of distant evergreen Norway spruce & Golden Autumn Alpine larch
 * trees across the mid-ground ridges & Dolomite valley floor in 1 draw call per species.
 *
 * Uses the exact same `hemiOctEncode` bijection baked by `scripts/bake_tree_impostors.py`.
 */
export class ForestImpostors {
  public readonly mesh: THREE.InstancedMesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.MeshPhysicalNodeMaterial;

  constructor(
    placements: ImpostorTreePlacement[],
    albedoTex: THREE.DataTexture,
    norTex: THREE.DataTexture,
    isLarch: boolean,
  ) {
    const count = placements.length;
    this.geometry = new THREE.PlaneGeometry(1, 1);

    const posArr = new Float32Array(count * 3);
    const metaArr = new Float32Array(count * 4); // height, width, yaw, seed
    for (let i = 0; i < count; i++) {
      const p = placements[i];
      posArr[i * 3] = p.x;
      posArr[i * 3 + 1] = p.y;
      posArr[i * 3 + 2] = p.z;
      metaArr[i * 4] = p.height;
      metaArr[i * 4 + 1] = p.width;
      metaArr[i * 4 + 2] = p.yaw;
      metaArr[i * 4 + 3] = p.seed;
    }

    this.geometry.setAttribute('aTreePos', new THREE.InstancedBufferAttribute(posArr, 3));
    this.geometry.setAttribute('aTreeMeta', new THREE.InstancedBufferAttribute(metaArr, 4));

    const aTreePos = attribute('aTreePos', 'vec3');
    const aTreeMeta = attribute('aTreeMeta', 'vec4');
    const height = aTreeMeta.x;
    const width = aTreeMeta.y;
    const yaw = aTreeMeta.z;
    const seed = aTreeMeta.w;

    // Upright cylindrical camera-facing billboard centered vertically at tree mid-height
    const center = aTreePos.add(vec3(0.0, height.mul(0.5), 0.0));
    const toCamXZ = vec3(
      cameraPosition.x.sub(center.x),
      float(0.0),
      cameraPosition.z.sub(center.z),
    );
    const fwd = normalize(toCamXZ.add(vec3(0.0, 0.0, 0.0001)));
    const right = normalize(vec3(fwd.z, float(0.0), fwd.x.negate()));

    const billboardWorld = center
      .add(right.mul(positionLocal.x.mul(width)))
      .add(vec3(0.0, positionLocal.y.mul(height), 0.0));

    // Hemisphere octahedral cell lookup matching `bake_tree_impostors.py`!
    const rawDir = normalize(cameraPosition.sub(center));
    const cY = cos(yaw.negate());
    const sY = sin(yaw.negate());
    const localDir = vec3(
      rawDir.x.mul(cY).sub(rawDir.z.mul(sY)),
      max(float(0.02), rawDir.y),
      rawDir.x.mul(sY).add(rawDir.z.mul(cY)),
    );
    const l1 = abs(localDir.x).add(abs(localDir.y)).add(abs(localDir.z)).max(0.0001);
    const px = localDir.x.div(l1);
    const pz = localDir.z.div(l1);
    const ox = px.add(pz);
    const oy = px.sub(pz);
    const octUV = clamp(vec2(ox, oy).mul(0.5).add(0.5), vec2(0.0), vec2(0.999));

    const cellIdx = floor(octUV.mul(GRID));
    const cellLocalUV = clamp(uv(), vec2(0.015), vec2(0.985));
    const atlasUV = cellIdx.add(cellLocalUV).mul(INV_GRID);

    const impSample = texture(albedoTex, atlasUV);
    const impNorSample = texture(norTex, atlasUV).rgb.mul(2.0).sub(1.0);
    // Rotate tangent-like billboard normal into world space for authentic Golden Hour side-lighting
    const worldNormal = normalize(
      right.mul(impNorSample.x).add(vec3(0.0, impNorSample.y, 0.0)).add(fwd.mul(impNorSample.z)),
    );

    const tintVar = mix(float(0.80), float(1.16), sin(seed.mul(31.7)).mul(0.5).add(0.5));
    // Rich overcast Eifel palette: deep blue-emerald Norway spruce + vivid autumn amber/copper beech
    const baseTint = isLarch ? vec3(1.06, 0.54, 0.16) : vec3(0.24, 0.50, 0.36);
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const backLit = pow(max(float(0.0), dot(viewDir, sunDirUniform.negate())), float(2.8));
    const rimTint = isLarch ? vec3(0.24, 0.12, 0.03) : vec3(0.06, 0.10, 0.07);

    this.material = new THREE.MeshPhysicalNodeMaterial({
      roughness: 0.62,
      diffuseRoughness: 0.72,
      clearcoat: 0.22,
      clearcoatRoughness: 0.38,
      envMapIntensity: 0.72,
      metalness: 0.0,
      alphaTest: 0.40,
      transparent: false,
      depthWrite: true,
      side: THREE.DoubleSide,
    });
    this.material.positionNode = billboardWorld;
    this.material.normalNode = worldNormal;
    this.material.colorNode = impSample.rgb.mul(baseTint).mul(tintVar);
    this.material.opacityNode = impSample.a;
    this.material.emissiveNode = impSample.rgb.mul(rimTint).mul(backLit.mul(0.65).add(0.05));

    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, count);
    this.mesh.name = isLarch ? 'forest_impostors_larch' : 'forest_impostors_spruce';
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = false;

    const id = new THREE.Matrix4();
    for (let i = 0; i < count; i++) this.mesh.setMatrixAt(i, id);
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
