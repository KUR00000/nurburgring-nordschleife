import * as THREE from 'three/webgpu';
import {
  cameraPosition,
  dot,
  float,
  interleavedGradientNoise,
  max,
  mix,
  normalLocal,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  screenCoordinate,
  sin,
  smoothstep,
  texture,
  uv,
  vec3,
} from 'three/tsl';
import { createTree } from 'threejs-tree-gen';
import type { LoadedAssets, PropAsset, PropPrimitive } from './AssetBank';
import { aeroSlipstreamPush, sunDirUniform, windTime } from './tslShared';

export interface ProcTreeBank {
  spruceA: PropAsset;
  spruceB: PropAsset;
  beechGreen: PropAsset;
  beechAutumn: PropAsset;
  oakRusset: PropAsset;
  birchGold: PropAsset;
  bushDense: PropAsset;
  bushAutumn: PropAsset;
  builtSpecies: string[];
}

function buildProcFoliageMat(
  srcMat: THREE.MeshStandardMaterial,
  tintRGB: [number, number, number],
  swayAmt: number,
  isBush: boolean,
): THREE.MeshSSSNodeMaterial {
  const mat = new THREE.MeshSSSNodeMaterial();
  mat.name = srcMat.name || 'proc_foliage';
  mat.alphaTest = isBush ? 0.30 : 0.38;
  mat.transparent = false;
  mat.depthWrite = true;
  mat.side = THREE.DoubleSide;
  mat.shadowSide = THREE.DoubleSide;
  mat.metalness = 0.0;
  // Damp waxy leaves & conifer needles catch crisp sky specular reflections!
  mat.roughness = 0.48;
  mat.diffuseRoughness = 0.62;
  mat.clearcoat = 0.42;
  mat.clearcoatRoughness = 0.26;
  mat.envMapIntensity = 0.95;
  mat.thicknessColorNode = vec3(tintRGB[0] * 0.42, tintRGB[1] * 0.48, tintRGB[2] * 0.18);
  mat.thicknessDistortionNode = float(0.24);
  mat.thicknessAmbientNode = float(0.08);
  mat.thicknessAttenuationNode = float(0.48);
  mat.thicknessPowerNode = float(2.5);
  mat.thicknessScaleNode = float(0.85);

  const mapTex = srcMat.map;
  if (mapTex) {
    mapTex.colorSpace = THREE.SRGBColorSpace;
    mapTex.needsUpdate = true;
    mat.map = mapTex;
  }
  if (srcMat.normalMap) {
    srcMat.normalMap.colorSpace = THREE.NoColorSpace;
    srcMat.normalMap.needsUpdate = true;
    mat.normalMap = srcMat.normalMap;
  }

  const hWeight = pow(positionLocal.y.clamp(0.0, 1.0), float(1.45));
  const seed = positionWorld.x.mul(0.15).add(positionWorld.z.mul(0.19));
  const sway = sin(windTime.mul(1.25).add(seed).add(positionLocal.x.mul(2.0)))
    .mul(float(swayAmt))
    .mul(hWeight);
  // Feature #9: Low roadside bushes & overhanging branches bow in the BMW M4 slipstream wake!
  const wake = aeroSlipstreamPush(positionWorld, isBush ? 0.24 : 0.08).mul(hWeight);
  mat.positionNode = positionLocal.add(vec3(sway, float(0.0), sway.mul(0.6))).add(wake);

  // Feature #15a: Seamless screen-door dithered LOD crossfade (fades out cleanly across 155m..220m)
  const camDist = positionWorld.sub(cameraPosition).length();
  const lodKeep = float(1.0).sub(smoothstep(float(155.0), float(225.0), camDist));
  const ditherNoise = interleavedGradientNoise(screenCoordinate.xy);
  mat.maskNode = ditherNoise.lessThan(lodKeep);

  const canopyDir = normalize(
    isBush ? vec3(positionLocal.x, float(0.85), positionLocal.z.add(0.001)) : vec3(positionLocal.x, float(0.45), positionLocal.z.add(0.001)),
  );
  mat.normalNode = normalize(mix(normalLocal, canopyDir, float(0.62)));

  if (mapTex) {
    const texSample = texture(mapTex, uv());
    // Deep volumetric crown self-shadowing (rich dark inner branches -> bright damp outer tips!)
    const vAo = mix(float(0.34), float(1.18), smoothstep(float(0.0), float(0.85), positionLocal.y));
    const col = texSample.rgb.mul(vec3(tintRGB[0], tintRGB[1], tintRGB[2])).mul(vAo);
    mat.colorNode = col;
    mat.opacityNode = texSample.a;

    // Translucent light refraction / transmission through damp outer leaf clusters
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const backLit = pow(max(float(0.0), dot(viewDir, sunDirUniform.negate())), float(2.5));
    const skyTrans = smoothstep(float(0.30), float(1.0), positionLocal.y);
    mat.emissiveNode = col.mul(vec3(0.26, 0.30, 0.14)).mul(backLit.mul(0.55).add(skyTrans.mul(0.12)));
  } else {
    mat.colorNode = vec3(tintRGB[0] * 0.25, tintRGB[1] * 0.45, tintRGB[2] * 0.22);
  }
  return mat;
}

function buildProcBarkMat(srcMat: THREE.MeshStandardMaterial, barkHex: number): THREE.MeshPhysicalNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial();
  mat.name = srcMat.name || 'proc_bark';
  // Rain-darkened damp tree bark catches subtle wet sky sheen!
  mat.diffuseRoughness = 0.72;
  mat.roughness = 0.62;
  mat.clearcoat = 0.18;
  mat.clearcoatRoughness = 0.45;
  mat.metalness = 0.0;
  mat.envMapIntensity = 0.72;
  if (srcMat.map) {
    srcMat.map.colorSpace = THREE.SRGBColorSpace;
    srcMat.map.needsUpdate = true;
    mat.map = srcMat.map;
  } else {
    mat.color.setHex(barkHex);
  }
  if (srcMat.normalMap) {
    srcMat.normalMap.colorSpace = THREE.NoColorSpace;
    srcMat.normalMap.needsUpdate = true;
    mat.normalMap = srcMat.normalMap;
  }
  return mat;
}

function convertProcObjectToAsset(
  obj: THREE.Object3D,
  foliageTint: [number, number, number],
  barkHex: number,
  isBush: boolean,
): PropAsset {
  obj.updateMatrixWorld(true);
  const rawMeshes: THREE.Mesh[] = [];
  obj.traverse((child) => {
    const m = child as THREE.Mesh;
    if (m.isMesh && m.geometry && m.geometry.attributes.position) {
      rawMeshes.push(m);
    }
  });
  if (rawMeshes.length === 0) return [];

  const combined = new THREE.Box3();
  const geos: THREE.BufferGeometry[] = [];
  for (const m of rawMeshes) {
    const g = m.geometry.clone();
    // Strip instanced attributes if present so standard InstancedMesh renders cleanly
    g.applyMatrix4(m.matrixWorld);
    if (!g.attributes.normal) g.computeVertexNormals();
    if (!g.attributes.uv) {
      const cnt = g.attributes.position.count;
      g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array(cnt * 2), 2));
    }
    g.computeBoundingBox();
    if (g.boundingBox) combined.union(g.boundingBox);
    geos.push(g);
  }

  const h = Math.max(0.01, combined.max.y - combined.min.y);
  const cx = 0.5 * (combined.min.x + combined.max.x);
  const cz = 0.5 * (combined.min.z + combined.max.z);
  const invH = 1.0 / h;

  const prims: PropPrimitive[] = [];
  for (let i = 0; i < rawMeshes.length; i++) {
    const m = rawMeshes[i];
    const g = geos[i];
    g.translate(-cx, -combined.min.y, -cz);
    g.scale(invH, invH, invH);
    g.computeBoundingBox();
    g.computeBoundingSphere();

    const srcMat = Array.isArray(m.material) ? m.material[0] : m.material;
    const std = (srcMat as THREE.MeshStandardMaterial)?.isMeshStandardMaterial
      ? (srcMat as THREE.MeshStandardMaterial)
      : new THREE.MeshStandardMaterial({ color: barkHex, roughness: 0.9 });

    const nm = (std.name || m.name || '').toLowerCase();
    const isFoliage =
      std.alphaTest > 0.01 ||
      std.transparent ||
      nm.includes('leaf') ||
      nm.includes('leaves') ||
      nm.includes('foliage') ||
      nm.includes('needle') ||
      nm.includes('crown') ||
      nm.includes('card') ||
      nm.includes('shoot');

    const mat = isFoliage
      ? buildProcFoliageMat(std, foliageTint, isBush ? 0.018 : 0.011, isBush)
      : buildProcBarkMat(std, barkHex);
    prims.push({ geometry: g, material: mat, isFoliage });
  }
  return prims;
}

function tryBuildSpecies(
  species: string,
  seed: number,
  height: number,
  foliageTint: [number, number, number],
  barkHex: number,
  isBush: boolean,
  fallback: PropAsset,
  builtLog: string[],
): PropAsset {
  try {
    const tree = createTree({
      species,
      seed,
      height,
      detail: 'balanced',
      resolution: 256,
    });
    const asset = convertProcObjectToAsset(tree, foliageTint, barkHex, isBush);
    if (asset.length > 0) {
      builtLog.push(`${species}#${seed}`);
      return asset;
    }
  } catch (err) {
    console.warn(`[ProcTreeBank] Fallback for "${species}":`, err);
  }
  return fallback;
}

/**
 * Generates real botanical Eifel Nürburgring tree & bush species using SamG-Coder/ProcThreeTree
 * (`threejs-tree-gen` v2.33.1), converted cleanly to WebGPU/WebGL2-safe TSL `PropAsset`s.
 */
export function buildProcTreeBank(fallbackAssets: LoadedAssets): ProcTreeBank {
  const builtSpecies: string[] = [];
  const t0 = performance.now();

  const spruceA = tryBuildSpecies(
    'Norway Spruce', 101, 18, [0.28, 0.56, 0.38], 0x2d2218, false,
    fallbackAssets.models.pineLod1, builtSpecies,
  );
  const spruceB = tryBuildSpecies(
    'Norway Spruce', 202, 16, [0.22, 0.48, 0.32], 0x261d16, false,
    fallbackAssets.models.pineLod1, builtSpecies,
  );
  const beechGreen = tryBuildSpecies(
    'European Beech', 303, 14, [0.48, 0.80, 0.24], 0x48443e, false,
    fallbackAssets.models.oakLod1, builtSpecies,
  );
  const beechAutumn = tryBuildSpecies(
    'European Beech', 404, 13, [1.22, 0.68, 0.16], 0x464038, false,
    fallbackAssets.models.larchLod1, builtSpecies,
  );
  const oakRusset = tryBuildSpecies(
    'English Oak', 505, 14, [1.14, 0.42, 0.12], 0x382e24, false,
    fallbackAssets.models.larchLod1, builtSpecies,
  );
  const birchGold = tryBuildSpecies(
    'Silver Birch', 606, 12, [1.28, 0.88, 0.18], 0xb8b2aa, false,
    fallbackAssets.models.larchLod1, builtSpecies,
  );
  const bushDense = tryBuildSpecies(
    'Common Hazel', 707, 3.2, [0.36, 0.68, 0.26], 0x3b3126, true,
    fallbackAssets.models.shrub, builtSpecies,
  );
  const bushAutumn = tryBuildSpecies(
    'Common Hawthorn', 808, 2.8, [0.96, 0.54, 0.16], 0x3a2e22, true,
    fallbackAssets.models.shrub, builtSpecies,
  );

  console.info(
    `[ProcTreeBank] Built ${builtSpecies.length}/8 ProcThreeTree species in ${Math.round(performance.now() - t0)}ms:`,
    builtSpecies.join(', '),
  );

  return {
    spruceA,
    spruceB,
    beechGreen,
    beechAutumn,
    oakRusset,
    birchGold,
    bushDense,
    bushAutumn,
    builtSpecies,
  };
}
