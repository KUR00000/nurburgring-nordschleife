import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  clamp,
  cos,
  float,
  mix,
  normalWorld,
  normalize,
  positionWorld,
  sin,
  smoothstep,
  texture,
  uv,
  vec3,
} from 'three/tsl';
import {
  CHUNK_LENGTH,
  ROAD_HALF_WIDTH,
  ROAD_MESH_HALF_WIDTH,
  fbm2D,
  roadBankAngle,
  roadElevationAt,
  sampleRoad,
  seededRandom,
  terrainHeight,
} from '../road/spline';
import type { LoadedAssets, PropAsset } from './AssetBank';
import { alpineGroundShade, cloudShadowMask, roadWetness, windTime } from './tslShared';

const CHUNKS_BEHIND = 1;
const CHUNKS_AHEAD = 7;
const ROAD_SEGMENTS_PER_CHUNK = 36;
const TERRAIN_SEGMENTS_PER_CHUNK = 20;

const ROAD_LATERAL_OFFSETS = [
  -ROAD_MESH_HALF_WIDTH, -4.35, -3.1, -1.6, 0, 1.6, 3.1, 4.35, ROAD_MESH_HALF_WIDTH,
];

const LATERAL_OFFSETS = [
  -175, -135, -100, -72, -50, -34, -22, -14.5, -10, -7.2, -5.4, -4.2,
  0,
  4.2, 5.4, 7.2, 10, 14.5, 22, 34, 50, 72, 100, 135, 175,
];

interface ChunkRecord {
  index: number;
  group: THREE.Group;
  nearGroup: THREE.Group;
  farGroup: THREE.Group;
  geometries: THREE.BufferGeometry[];
  materials: THREE.Material[];
  shadowCasters: THREE.InstancedMesh[];
}

/**
 * Computes exact world-space boundingBox & boundingSphere across all instance matrices
 * so Three.js can perform real frustum culling across main, pre-pass, and CSM cascades!
 */
function computeInstancedBounds(inst: THREE.InstancedMesh): void {
  const geo = inst.geometry;
  if (!geo.boundingBox) geo.computeBoundingBox();
  const baseBox = geo.boundingBox;
  if (!baseBox) return;

  const worldBox = new THREE.Box3();
  const mat = new THREE.Matrix4();
  const instBox = new THREE.Box3();

  for (let i = 0; i < inst.count; i++) {
    inst.getMatrixAt(i, mat);
    instBox.copy(baseBox).applyMatrix4(mat);
    worldBox.union(instBox);
  }

  if (!worldBox.isEmpty()) {
    inst.boundingBox = worldBox;
    inst.boundingSphere = new THREE.Sphere();
    worldBox.getBoundingSphere(inst.boundingSphere);
    inst.frustumCulled = true;
  }
}

export class ChunkManager {
  private readonly scene: THREE.Scene;
  private readonly assets: LoadedAssets;
  private readonly chunks = new Map<number, ChunkRecord>();
  private readonly roadMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly terrainMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly wireMaterial: THREE.LineBasicNodeMaterial;
  private readonly bollardAsset: PropAsset;
  private readonly guardrailAsset: PropAsset;
  private readonly stoneWallAsset: PropAsset;
  private readonly chevronSignAsset: PropAsset;
  private readonly kmStoneAsset: PropAsset;
  private lastCenterChunk = Number.NaN;

  constructor(scene: THREE.Scene, assets: LoadedAssets) {
    this.scene = scene;
    this.assets = assets;

    // Physical HDR Asphalt (`MeshPhysicalNodeMaterial`!) on a 9-vertex crowned & banked
    // ribbon with crumbling feathered outer edges, subtle repaired tar patches, worn dual
    // tire tracks, and a ready `roadWetness` hook for optional puddles later!
    this.roadMaterial = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.roadNor,
      normalScale: new THREE.Vector2(1.3, 1.3),
      roughnessMap: assets.textures.roadRough,
      roughness: 0.85,
      metalness: 0.04,
      clearcoat: 0.14,
      clearcoatRoughness: 0.42,
      alphaTest: 0.35,
      transparent: false,
      depthWrite: true,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    const roadUV = uv();
    const roadSample = texture(assets.textures.road, roadUV).rgb;
    const roadRoughSample = texture(assets.textures.roadRough, roadUV).g;

    const trackL = float(1.0).sub(smoothstep(float(0.03), float(0.11), abs(roadUV.x.sub(0.27))));
    const trackR = float(1.0).sub(smoothstep(float(0.03), float(0.11), abs(roadUV.x.sub(0.73))));
    const trackMask = trackL.add(trackR).clamp(0.0, 1.0);

    // Subtle macro weathering + dark asphalt repair patches along the mountain road
    const roadMacro = sin(positionWorld.z.mul(0.037)).mul(0.5).add(0.5);
    const patchWave = sin(positionWorld.z.mul(0.095).add(positionWorld.x.mul(0.06))).mul(
      cos(positionWorld.z.mul(0.041).sub(positionWorld.x.mul(0.08))),
    );
    const repairPatch = smoothstep(float(0.62), float(0.76), patchWave).mul(
      float(1.0).sub(smoothstep(float(0.32), float(0.46), abs(roadUV.x.sub(0.5)))),
    );
    const wearShade = mix(float(0.92), float(1.06), roadMacro)
      .mul(mix(float(1.0), float(0.78), trackMask))
      .mul(mix(float(1.0), float(0.76), repairPatch.mul(0.65)));

    // Organic crumbling gravel edge breakup (eliminates razor-straight polygon ribbon edge!)
    const edgeNoise = sin(positionWorld.z.mul(0.62).add(positionWorld.x.mul(0.47)))
      .mul(0.5)
      .add(cos(positionWorld.z.mul(1.85).sub(positionWorld.x.mul(1.12))).mul(0.35))
      .mul(0.025);
    const distFromCenter = abs(roadUV.x.sub(0.5)).add(edgeNoise);
    const shoulderMask = smoothstep(float(0.36), float(0.48), distFromCenter);
    const edgeBreakup = float(1.0).sub(smoothstep(float(0.465), float(0.51), distFromCenter));

    // Organic multi-octave patchy wet puddles (default 0.55 Damp After Rain; toggle with R key!)
    const puddleNoiseA = sin(positionWorld.x.mul(0.34).add(positionWorld.z.mul(0.23)))
      .mul(cos(positionWorld.z.mul(0.17).sub(positionWorld.x.mul(0.29))))
      .mul(0.5)
      .add(0.5);
    const puddleNoiseB = sin(positionWorld.x.mul(1.12).sub(positionWorld.z.mul(0.78)))
      .mul(cos(positionWorld.z.mul(0.95).add(positionWorld.x.mul(0.63))))
      .mul(0.5)
      .add(0.5);
    const puddleNoise = puddleNoiseA.mul(0.68).add(puddleNoiseB.mul(0.32));
    const puddleMask = smoothstep(float(0.55), float(0.78), puddleNoise)
      .mul(trackMask.max(shoulderMask.mul(0.65)).max(float(0.20)))
      .mul(roadWetness)
      .clamp(0.0, 1.0);

    // Road wear decals: meandering glossy tar crack-seal ribbons + apex rubber skid marks + pine-needle shoulder drifts
    const tarPath = abs(
      roadUV.x.sub(0.5).sub(sin(positionWorld.z.mul(0.085)).mul(0.11)).sub(cos(positionWorld.z.mul(0.23)).mul(0.025)),
    );
    const tarBreak = smoothstep(float(0.28), float(0.58), sin(positionWorld.z.mul(0.032).add(1.4)).mul(0.5).add(0.5));
    const tarMask = float(1.0).sub(smoothstep(float(0.004), float(0.011), tarPath)).mul(tarBreak);

    const skidNoise = smoothstep(float(0.55), float(0.85), sin(positionWorld.z.mul(0.045).add(positionWorld.x.mul(0.03))));
    const skidMask = trackMask.mul(skidNoise).mul(0.45);

    const needleNoise = sin(positionWorld.z.mul(0.42).add(positionWorld.x.mul(0.71))).mul(0.5).add(0.5);
    const needleDriftMask = smoothstep(float(0.37), float(0.47), distFromCenter).mul(needleNoise).mul(0.65);

    const cloudShade = cloudShadowMask(positionWorld.xz);

    let roadCol = mix(
      roadSample.mul(wearShade),
      roadSample.mul(vec3(0.94, 0.86, 0.74)),
      shoulderMask.mul(0.48),
    );
    roadCol = mix(roadCol, vec3(0.14, 0.085, 0.042), needleDriftMask.mul(0.48));
    roadCol = roadCol.mul(mix(float(1.0), float(0.74), skidMask));
    roadCol = roadCol.mul(mix(float(1.0), float(0.42), tarMask));
    roadCol = roadCol.mul(mix(float(1.0), float(0.50), puddleMask));
    this.roadMaterial.colorNode = roadCol.mul(cloudShade);
    this.roadMaterial.opacityNode = edgeBreakup;

    const baseRough = mix(
      mix(roadRoughSample.mul(0.88), float(0.44), trackMask.mul(0.75)),
      float(0.96),
      shoulderMask,
    );
    const decaledRough = mix(baseRough, float(0.28), tarMask.mul(0.85));
    this.roadMaterial.roughnessNode = mix(decaledRough, float(0.11), puddleMask);
    // EON powdery dry asphalt -> glossy wet film inside puddles
    this.roadMaterial.diffuseRoughnessNode = mix(float(0.88), float(0.06), puddleMask);
    this.roadMaterial.clearcoatNode = trackMask
      .mul(float(1.0).sub(shoulderMask))
      .mul(0.22)
      .max(tarMask.mul(0.48))
      .max(puddleMask.mul(0.96));

    // Flatten aggregate bump + blend gentle wind ripples inside rainwater puddles so SSR shimmers cleanly
    const ripX = sin(positionWorld.x.mul(7.5).add(windTime.mul(3.1))).mul(0.012);
    const ripZ = cos(positionWorld.z.mul(6.8).sub(windTime.mul(2.6))).mul(0.012);
    const waterNormal = normalize(vec3(ripX, float(1.0), ripZ));
    this.roadMaterial.normalNode = normalize(mix(normalWorld, waterNormal, puddleMask.mul(0.82)));

    // 4-Layer pure TSL HDR Terrain Shader with EON rough diffuse & moving cloud shadows
    this.terrainMaterial = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.grassNor,
      normalScale: new THREE.Vector2(1.4, 1.4),
      roughness: 0.94,
      diffuseRoughness: 0.92,
      metalness: 0.0,
    });

    const aRoadDist = attribute('aRoadDist', 'float');
    const aBiome = attribute('aBiome', 'float');
    this.terrainMaterial.colorNode = alpineGroundShade(
      positionWorld,
      normalWorld,
      aRoadDist,
      aBiome,
      assets.textures.grass,
      assets.textures.forestDiff,
      assets.textures.forestNor,
      assets.textures.cliffDiff,
      assets.textures.cliffNor,
    ).mul(cloudShade);

    const fRough = texture(assets.textures.forestRough, positionWorld.xz.mul(0.19)).g;
    const anR = abs(normalWorld);
    const rockUVR = mix(
      positionWorld.xy,
      positionWorld.zy,
      smoothstep(float(0.45), float(0.55), anR.x.sub(anR.z)),
    ).mul(0.055);
    const rRough = texture(assets.textures.cliffRough, rockUVR).g;
    const slopeR = smoothstep(float(0.68), float(0.42), normalWorld.y);
    this.terrainMaterial.roughnessNode = clamp(
      mix(mix(float(0.94), fRough, aBiome.mul(0.5)), mix(float(0.76), float(0.96), rRough), slopeR),
      float(0.70),
      float(0.98),
    );

    this.wireMaterial = new THREE.LineBasicNodeMaterial({
      color: 0x3b352c,
      transparent: true,
      opacity: 0.8,
    });

    // Alpine Civil Architecture Props
    this.bollardAsset = ChunkManager.createBollardAsset();
    this.guardrailAsset = ChunkManager.createGuardrailAsset();
    this.stoneWallAsset = ChunkManager.createStoneWallAsset(assets);
    this.chevronSignAsset = ChunkManager.createChevronSignAsset();
    this.kmStoneAsset = ChunkManager.createKilometerStoneAsset();
  }

  /** Classic weathered European limestone roadside kilometer marker stone (every 100 m). */
  private static createKilometerStoneAsset(): PropAsset {
    const baseGeo = new THREE.BoxGeometry(0.32, 0.56, 0.16);
    baseGeo.translate(0, 0.24, 0);
    const baseMat = new THREE.MeshStandardNodeMaterial({
      color: 0xd8d3c8,
      roughness: 0.90,
      metalness: 0.0,
    });
    const capGeo = new THREE.CylinderGeometry(0.16, 0.16, 0.16, 12, 1, false, 0, Math.PI);
    capGeo.rotateX(Math.PI / 2);
    capGeo.rotateZ(Math.PI / 2);
    capGeo.translate(0, 0.52, 0);
    const capMat = new THREE.MeshStandardNodeMaterial({
      color: 0xb84a32,
      roughness: 0.80,
      metalness: 0.0,
    });
    return [
      { geometry: baseGeo, material: baseMat, isFoliage: false },
      { geometry: capGeo, material: capMat, isFoliage: false },
    ];
  }

  private static createBollardAsset(): PropAsset {
    const bodyGeo = new THREE.CylinderGeometry(0.052, 0.068, 0.92, 8);
    bodyGeo.translate(0, 0.46, 0);
    const bodyMat = new THREE.MeshStandardNodeMaterial({
      color: 0xd8d2c6,
      roughness: 0.72,
      metalness: 0.05,
    });

    const capGeo = new THREE.CylinderGeometry(0.053, 0.054, 0.19, 8);
    capGeo.translate(0, 0.83, 0);
    const capMat = new THREE.MeshStandardNodeMaterial({
      color: 0x1c1d20,
      roughness: 0.55,
      metalness: 0.12,
    });

    const reflGeo = new THREE.CylinderGeometry(0.056, 0.056, 0.075, 8);
    reflGeo.translate(0, 0.71, 0);
    const reflMat = new THREE.MeshStandardNodeMaterial({
      color: 0xffa834,
      roughness: 0.22,
      metalness: 0.65,
    });
    reflMat.emissiveNode = vec3(1.1, 0.52, 0.08);

    return [
      { geometry: bodyGeo, material: bodyMat, isFoliage: false },
      { geometry: capGeo, material: capMat, isFoliage: false },
      { geometry: reflGeo, material: reflMat, isFoliage: false },
    ];
  }

  /** Authentic European Dolomite/Swiss timber-clad steel mountain guardrail segment (4.1m long). */
  private static createGuardrailAsset(): PropAsset {
    const postGeo = new THREE.BoxGeometry(0.11, 0.95, 0.09);
    postGeo.translate(0, 0.36, 0);
    const postMat = new THREE.MeshStandardNodeMaterial({
      color: 0x45494e,
      roughness: 0.58,
      metalness: 0.62,
    });

    const railGeo = new THREE.CylinderGeometry(0.095, 0.095, 4.15, 8);
    railGeo.rotateX(Math.PI / 2);
    railGeo.translate(-0.10, 0.72, 0);
    const railMat = new THREE.MeshStandardNodeMaterial({
      color: 0x7b5c3e,
      roughness: 0.90,
      metalness: 0.0,
    });

    const bracketGeo = new THREE.BoxGeometry(0.14, 0.08, 0.12);
    bracketGeo.translate(-0.04, 0.72, 0);
    const bracketMat = new THREE.MeshStandardNodeMaterial({
      color: 0x2c3035,
      roughness: 0.50,
      metalness: 0.70,
    });

    return [
      { geometry: postGeo, material: postMat, isFoliage: false },
      { geometry: railGeo, material: railMat, isFoliage: false },
      { geometry: bracketGeo, material: bracketMat, isFoliage: false },
    ];
  }

  /** Layered alpine dry-stone retaining wall module textured with HDR limestone EXR maps. */
  private static createStoneWallAsset(assets: LoadedAssets): PropAsset {
    const wallGeo = new THREE.BoxGeometry(0.95, 1.55, 4.2);
    wallGeo.translate(0, 0.62, 0);
    const wallMat = new THREE.MeshStandardNodeMaterial({
      map: assets.textures.cliffDiff,
      normalMap: assets.textures.cliffNor,
      normalScale: new THREE.Vector2(1.8, 1.8),
      roughnessMap: assets.textures.cliffRough,
      roughness: 0.94,
      metalness: 0.0,
    });
    wallMat.colorNode = texture(assets.textures.cliffDiff, positionWorld.zy.mul(0.32))
      .rgb.mul(vec3(0.86, 0.84, 0.80));

    const capGeo = new THREE.BoxGeometry(1.06, 0.18, 4.26);
    capGeo.translate(0, 1.44, 0);
    const capMat = new THREE.MeshStandardNodeMaterial({
      color: 0x626758,
      roughness: 0.95,
      metalness: 0.0,
    });

    return [
      { geometry: wallGeo, material: wallMat, isFoliage: false },
      { geometry: capGeo, material: capMat, isFoliage: false },
    ];
  }

  /** European black-and-white / amber alpine curve warning chevron sign on steel post. */
  private static createChevronSignAsset(): PropAsset {
    const postGeo = new THREE.CylinderGeometry(0.036, 0.042, 1.95, 8);
    postGeo.translate(0, 0.86, 0);
    const postMat = new THREE.MeshStandardNodeMaterial({
      color: 0x60656b,
      roughness: 0.52,
      metalness: 0.72,
    });

    const boardGeo = new THREE.BoxGeometry(0.68, 0.52, 0.04);
    boardGeo.translate(0, 1.62, 0.03);
    const boardMat = new THREE.MeshStandardNodeMaterial({
      color: 0x1c1d21,
      roughness: 0.48,
      metalness: 0.12,
    });

    // Simple procedural crisp reflective chevron bar (warm gold/white)
    const barGeo = new THREE.BoxGeometry(0.56, 0.11, 0.05);
    barGeo.rotateZ(0.52);
    barGeo.translate(0, 1.72, 0.04);
    const barMat = new THREE.MeshStandardNodeMaterial({
      color: 0xffe4b0,
      roughness: 0.25,
      metalness: 0.4,
    });
    barMat.emissiveNode = vec3(0.45, 0.30, 0.10);

    const barGeo2 = new THREE.BoxGeometry(0.56, 0.11, 0.05);
    barGeo2.rotateZ(-0.52);
    barGeo2.translate(0, 1.52, 0.04);

    return [
      { geometry: postGeo, material: postMat, isFoliage: false },
      { geometry: boardGeo, material: boardMat, isFoliage: false },
      { geometry: barGeo, material: barMat, isFoliage: false },
      { geometry: barGeo2, material: barMat, isFoliage: false },
    ];
  }

  public update(playerS: number): void {
    const centerChunk = Math.floor(playerS / CHUNK_LENGTH);
    if (centerChunk === this.lastCenterChunk) return;
    this.lastCenterChunk = centerChunk;

    const minChunk = centerChunk - CHUNKS_BEHIND;
    const maxChunk = centerChunk + CHUNKS_AHEAD;

    for (const [idx, rec] of this.chunks) {
      if (idx < minChunk || idx > maxChunk) {
        this.scene.remove(rec.group);
        for (const g of rec.geometries) g.dispose();
        for (const m of rec.materials) m.dispose();
        this.chunks.delete(idx);
      }
    }

    for (let idx = minChunk; idx <= maxChunk; idx++) {
      if (!this.chunks.has(idx)) {
        const rec = this.buildChunk(idx);
        this.chunks.set(idx, rec);
        this.scene.add(rec.group);
      }
    }

    for (const rec of this.chunks.values()) {
      const delta = rec.index - centerChunk;
      const isNear = delta >= -1 && delta <= 2;
      rec.nearGroup.visible = isNear;
      rec.farGroup.visible = !isNear;
      const castShadow = delta >= -1 && delta <= 1;
      for (const inst of rec.shadowCasters) {
        inst.castShadow = castShadow;
      }
    }
  }

  public reset(): void {
    for (const rec of this.chunks.values()) {
      this.scene.remove(rec.group);
      for (const g of rec.geometries) g.dispose();
      for (const m of rec.materials) m.dispose();
    }
    this.chunks.clear();
    this.lastCenterChunk = Number.NaN;
  }

  private buildChunk(chunkIdx: number): ChunkRecord {
    const group = new THREE.Group();
    group.name = `chunk_${chunkIdx}`;
    const nearGroup = new THREE.Group();
    const farGroup = new THREE.Group();
    group.add(nearGroup, farGroup);

    const geometries: THREE.BufferGeometry[] = [];
    const materials: THREE.Material[] = [];
    const shadowCasters: THREE.InstancedMesh[] = [];

    const sStart = chunkIdx * CHUNK_LENGTH;
    const sEnd = sStart + CHUNK_LENGTH;

    const roadGeo = this.buildRoadGeometry(sStart, sEnd);
    geometries.push(roadGeo);
    const roadMesh = new THREE.Mesh(roadGeo, this.roadMaterial);
    roadMesh.receiveShadow = true;
    roadMesh.castShadow = false;
    group.add(roadMesh);

    const terrainGeo = this.buildTerrainGeometry(sStart, sEnd);
    geometries.push(terrainGeo);
    const terrainMesh = new THREE.Mesh(terrainGeo, this.terrainMaterial);
    terrainMesh.receiveShadow = true;
    terrainMesh.castShadow = false;
    group.add(terrainMesh);

    this.populateProps(chunkIdx, sStart, sEnd, nearGroup, farGroup, geometries, shadowCasters);

    return { index: chunkIdx, group, nearGroup, farGroup, geometries, materials, shadowCasters };
  }

  /**
   * 9-vertex wide crowned & curve-banked road ribbon so low Golden Hour sun
   * sweeps authentically across the parabolic center camber!
   */
  private buildRoadGeometry(sStart: number, sEnd: number): THREE.BufferGeometry {
    const segs = ROAD_SEGMENTS_PER_CHUNK;
    const cols = ROAD_LATERAL_OFFSETS.length;
    const verts = new Float32Array((segs + 1) * cols * 3);
    const uvs = new Float32Array((segs + 1) * cols * 2);
    const indices: number[] = [];
    const tileLen = 15.5;

    for (let i = 0; i <= segs; i++) {
      const s = sStart + (i / segs) * (sEnd - sStart);
      const sample = sampleRoad(s);
      const vCoord = s / tileLen;

      for (let j = 0; j < cols; j++) {
        const lat = ROAD_LATERAL_OFFSETS[j];
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = roadElevationAt(sample, lat) + 0.04;

        const k = i * cols + j;
        verts[k * 3] = wx;
        verts[k * 3 + 1] = wy;
        verts[k * 3 + 2] = wz;

        uvs[k * 2] = (lat + ROAD_MESH_HALF_WIDTH) / (ROAD_MESH_HALF_WIDTH * 2);
        uvs[k * 2 + 1] = vCoord;
      }
    }

    for (let i = 0; i < segs; i++) {
      for (let j = 0; j < cols - 1; j++) {
        const a = i * cols + j;
        const b = a + 1;
        const c = (i + 1) * cols + j;
        const d = c + 1;
        indices.push(a, b, c, b, d, c);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  }

  private buildTerrainGeometry(sStart: number, sEnd: number): THREE.BufferGeometry {
    const segsS = TERRAIN_SEGMENTS_PER_CHUNK;
    const cols = LATERAL_OFFSETS.length;
    const verts = new Float32Array((segsS + 1) * cols * 3);
    const uvs = new Float32Array((segsS + 1) * cols * 2);
    const roadDistAttr = new Float32Array((segsS + 1) * cols);
    const biomeAttr = new Float32Array((segsS + 1) * cols);
    const indices: number[] = [];

    for (let i = 0; i <= segsS; i++) {
      const s = sStart + (i / segsS) * (sEnd - sStart);
      const sample = sampleRoad(s);
      const bank = roadBankAngle(sample.curvature);
      for (let j = 0; j < cols; j++) {
        const lat = LATERAL_OFFSETS[j];
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        // Blend roadbank tilt near the curb so shoulder hugs banked tarmac without cracks!
        const bankBlend = Math.exp(-Math.max(0, Math.abs(lat) - ROAD_HALF_WIDTH) * 0.25);
        const wy = terrainHeight(s, lat, wx, wz) + Math.sin(bank) * lat * bankBlend * 0.6;

        const k = i * cols + j;
        verts[k * 3] = wx;
        verts[k * 3 + 1] = wy;
        verts[k * 3 + 2] = wz;

        uvs[k * 2] = wx * 0.16;
        uvs[k * 2 + 1] = wz * 0.16;

        roadDistAttr[k] = Math.abs(lat);
        biomeAttr[k] = sample.biome;
      }
    }

    for (let i = 0; i < segsS; i++) {
      for (let j = 0; j < cols - 1; j++) {
        const a = i * cols + j;
        const b = a + 1;
        const c = (i + 1) * cols + j;
        const d = c + 1;
        indices.push(a, b, c, b, d, c);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setAttribute('aRoadDist', new THREE.BufferAttribute(roadDistAttr, 1));
    geo.setAttribute('aBiome', new THREE.BufferAttribute(biomeAttr, 1));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  }

  private populateProps(
    chunkIdx: number,
    sStart: number,
    sEnd: number,
    nearGroup: THREE.Group,
    farGroup: THREE.Group,
    geometries: THREE.BufferGeometry[],
    shadowCasters: THREE.InstancedMesh[],
  ): void {
    const rand = seededRandom(chunkIdx * 92821 + 1337);
    const dummy = new THREE.Object3D();

    const pineMatsV0: THREE.Matrix4[] = [];
    const pineMatsV1: THREE.Matrix4[] = [];
    const pineMatsV2: THREE.Matrix4[] = [];
    const pineMatsAll: THREE.Matrix4[] = [];
    const larchMatsV0: THREE.Matrix4[] = [];
    const larchMatsV1: THREE.Matrix4[] = [];
    const larchMatsAll: THREE.Matrix4[] = [];
    const oakMats: THREE.Matrix4[] = [];
    const saplingMats: THREE.Matrix4[] = [];
    const fernMats: THREE.Matrix4[] = [];
    const shrubMats: THREE.Matrix4[] = [];
    const rockMats: THREE.Matrix4[] = [];
    const rockMossMats: THREE.Matrix4[] = [];
    const branchMats: THREE.Matrix4[] = [];
    const debrisMats: THREE.Matrix4[] = [];
    const stumpMats: THREE.Matrix4[] = [];
    const fenceMats: THREE.Matrix4[] = [];
    const bollardMats: THREE.Matrix4[] = [];
    const guardrailMats: THREE.Matrix4[] = [];
    const stoneWallMats: THREE.Matrix4[] = [];
    const chevronMats: THREE.Matrix4[] = [];
    const kmStoneMats: THREE.Matrix4[] = [];
    const fenceWireVerts: number[] = [];

    const pushTransform = (
      arr: THREE.Matrix4[],
      x: number,
      y: number,
      z: number,
      sx: number,
      sy: number,
      sz: number,
      ry: number,
      rx = 0,
      rz = 0,
    ) => {
      dummy.position.set(x, y, z);
      dummy.rotation.set(rx, ry, rz);
      dummy.scale.set(sx, sy, sz);
      dummy.updateMatrix();
      arr.push(dummy.matrix.clone());
    };

    const pushPine = (
      x: number,
      y: number,
      z: number,
      w: number,
      h: number,
      ry: number,
      rx: number,
      rz: number,
    ) => {
      dummy.position.set(x, y, z);
      dummy.rotation.set(rx, ry, rz);
      dummy.scale.set(w, h, w);
      dummy.updateMatrix();
      const mat = dummy.matrix.clone();
      const pick = rand();
      // Mix ~18% fiery Golden Autumn Alpine Larches alongside evergreen Norway spruces!
      if (pick < 0.18) {
        larchMatsAll.push(mat);
        if (pick < 0.09) larchMatsV0.push(mat);
        else larchMatsV1.push(mat);
      } else {
        pineMatsAll.push(mat);
        if (pick < 0.46) pineMatsV0.push(mat);
        else if (pick < 0.73) pineMatsV1.push(mat);
        else pineMatsV2.push(mat);
      }
    };

    // --- 1. Trees spread across 3 asymmetrical Norway spruce variants + oaks ---
    for (let i = 0; i < 50; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = sampleRoad(s);
      const side = rand() < 0.5 ? -1 : 1;

      const latDist =
        sample.biome < 0.45 && side < 0
          ? 28 + Math.pow(rand(), 0.9) * 85
          : 9.0 + Math.pow(rand(), 1.3) * 95;

      const lat = side * latDist;
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = terrainHeight(s, lat, wx, wz);

      if (wy - sample.pos.y > 46 && sample.biome > 0.5) continue;
      if (sample.biome < 0.45 && fbm2D(wx * 0.04, wz * 0.04, 2) < 0.44) continue;

      if (rand() < sample.biome * 0.9 + 0.08) {
        const h = 15.0 + rand() * 13.0;
        const w = h * (0.85 + rand() * 0.25);
        pushPine(
          wx,
          wy - 0.35,
          wz,
          w,
          h,
          rand() * Math.PI * 2,
          (rand() - 0.5) * 0.04,
          (rand() - 0.5) * 0.04,
        );
      } else {
        const h = 8.5 + rand() * 6.5;
        const w = h * (0.95 + rand() * 0.28);
        pushTransform(
          oakMats,
          wx,
          wy - 0.25,
          wz,
          w,
          h,
          w,
          rand() * Math.PI * 2,
          (rand() - 0.5) * 0.04,
          (rand() - 0.5) * 0.04,
        );
      }
    }

    // Dense towering Alpine Pass spruce wall framing the golden bend
    for (let i = 0; i < 24; i++) {
      const s = sStart + (i / 24) * (sEnd - sStart) + (rand() - 0.5) * 2.2;
      const sample = sampleRoad(s);
      if (sample.biome < 0.48) continue;

      for (const side of [-1, 1]) {
        if (rand() > 0.84) continue;
        const lat = side * (9.2 + rand() * 6.6);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = terrainHeight(s, lat, wx, wz);
        const h = 17.5 + rand() * 11.5;
        const w = h * (0.84 + rand() * 0.24);
        pushPine(
          wx,
          wy - 0.45,
          wz,
          w,
          h,
          rand() * Math.PI * 2,
          (rand() - 0.5) * 0.03,
          (rand() - 0.5) * 0.03,
        );
      }
    }

    // --- 2. Young spruce saplings along Alpine embankments ---
    for (let i = 0; i < 12; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = sampleRoad(s);
      if (sample.biome < 0.35) continue;
      const side = rand() < 0.5 ? -1 : 1;
      const lat = side * (ROAD_MESH_HALF_WIDTH + 1.8 + rand() * 4.8);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = terrainHeight(s, lat, wx, wz);
      const h = 1.15 + rand() * 1.45;
      const w = h * (1.05 + rand() * 0.25);
      pushTransform(saplingMats, wx, wy - 0.12, wz, w, h, w, rand() * Math.PI * 2);
    }

    // --- 3. Poly Haven ferns & shrubs ---
    for (let i = 0; i < 30; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = sampleRoad(s);
      if (sample.biome < 0.3 && rand() < 0.65) continue;
      const side = rand() < 0.5 ? -1 : 1;
      const lat = side * (ROAD_MESH_HALF_WIDTH + 0.9 + rand() * 8.5);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = terrainHeight(s, lat, wx, wz);
      const h = 0.5 + rand() * 0.6;
      const w = h * (1.0 + rand() * 0.42);
      pushTransform(fernMats, wx, wy - 0.08, wz, w, h, w, rand() * Math.PI * 2);
    }

    for (let i = 0; i < 16; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = sampleRoad(s);
      const side = rand() < 0.5 ? -1 : 1;
      const minEdge = sample.biome < 0.58 && side > 0 ? 7.8 : 6.6;
      const lat = side * (minEdge + rand() * 14.0);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = terrainHeight(s, lat, wx, wz);
      const h = 0.8 + rand() * 0.9;
      const w = h * (0.95 + rand() * 0.35);
      pushTransform(shrubMats, wx, wy - 0.14, wz, w, h, w, rand() * Math.PI * 2);
    }

    // --- 4. Poly Haven forest-floor litter ---
    for (let i = 0; i < 22; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = sampleRoad(s);
      if (sample.biome < 0.32) continue;
      const side = rand() < 0.5 ? -1 : 1;
      const lat = side * (ROAD_MESH_HALF_WIDTH + 0.55 + rand() * 8.5);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = terrainHeight(s, lat, wx, wz);
      const scale = 0.38 + rand() * 0.45;
      pushTransform(
        branchMats,
        wx,
        wy - 0.04,
        wz,
        scale * 1.4,
        scale * 0.65,
        scale * 1.4,
        rand() * Math.PI * 2,
        (rand() - 0.5) * 0.25,
        (rand() - 0.5) * 0.25,
      );
    }

    for (let i = 0; i < 28; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = sampleRoad(s);
      if (sample.biome < 0.35) continue;
      const side = rand() < 0.5 ? -1 : 1;
      const lat = side * (ROAD_MESH_HALF_WIDTH + 0.4 + rand() * 7.2);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = terrainHeight(s, lat, wx, wz);
      const scale = 0.26 + rand() * 0.36;
      pushTransform(
        debrisMats,
        wx,
        wy - 0.04,
        wz,
        scale * 1.4,
        scale * 0.72,
        scale * 1.4,
        rand() * Math.PI * 2,
        (rand() - 0.5) * 0.2,
        (rand() - 0.5) * 0.2,
      );
    }

    for (let i = 0; i < 5; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = sampleRoad(s);
      if (sample.biome < 0.45) continue;
      const side = rand() < 0.5 ? -1 : 1;
      const lat = side * (ROAD_MESH_HALF_WIDTH + 2.8 + rand() * 9.0);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = terrainHeight(s, lat, wx, wz);
      const h = 0.65 + rand() * 0.55;
      pushTransform(stumpMats, wx, wy - 0.14, wz, h * 1.25, h, h * 1.25, rand() * Math.PI * 2);
    }

    // --- 5. Grounded mossy boulders + small roadside stones ---
    for (let i = 0; i < 32; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = sampleRoad(s);
      const side = rand() < 0.5 ? -1 : 1;
      const isSmallStone = i >= 10;
      const lat = isSmallStone
        ? side * (ROAD_MESH_HALF_WIDTH + 0.3 + rand() * 5.2)
        : side * (7.2 + rand() * 22.0);
      const radius = isSmallStone
        ? 0.18 + rand() * 0.36
        : 0.72 + Math.pow(rand(), 1.5) * 1.85;

      const yL = terrainHeight(s, lat - radius * 0.75);
      const yR = terrainHeight(s, lat + radius * 0.75);
      const yF = terrainHeight(s + radius * 0.75, lat);
      const yB = terrainHeight(s - radius * 0.75, lat);
      const minY = Math.min(yL, yR, yF, yB);
      const slopeRoll = Math.atan2(yR - yL, radius * 1.5) * 0.6;
      const slopePitch = Math.atan2(yF - yB, radius * 1.5) * 0.6;

      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const scaleH = radius * (0.65 + rand() * 0.38);
      const scaleW = radius * (1.05 + rand() * 0.35);

      const target = rand() < 0.5 ? rockMats : rockMossMats;
      pushTransform(
        target,
        wx,
        minY - scaleH * 0.30,
        wz,
        scaleW,
        scaleH,
        scaleW * (0.88 + rand() * 0.24),
        rand() * Math.PI * 2,
        slopePitch + (rand() - 0.5) * 0.14,
        -slopeRoll + (rand() - 0.5) * 0.14,
      );
    }

    // --- 6. European Alpine timber guardrails, retaining walls, chevron signs & bollards ---
    for (let s = sStart; s < sEnd; s += 4.0) {
      const sample = sampleRoad(s);
      const absCurv = Math.abs(sample.curvature);
      const roadYaw = Math.atan2(-sample.tangent.x, -sample.tangent.z);
      const roadPitch = Math.asin(Math.max(-0.4, Math.min(0.4, sample.tangent.y)));

      // Timber-clad guardrail continuously along outer side of sweeping curves
      if (absCurv > 0.0042) {
        const outerSide = sample.curvature > 0 ? -1 : 1;
        const lat = outerSide * (ROAD_MESH_HALF_WIDTH + 0.12);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = roadElevationAt(sample, lat);
        const railYaw = outerSide > 0 ? roadYaw : roadYaw + Math.PI;
        pushTransform(guardrailMats, wx, wy - 0.05, wz, 1, 1, 1, railYaw, roadPitch, 0);
      }

      // Mossy dry-stone retaining wall along steep Alpine Pass cut-banks (recessed cleanly behind rail)
      if (sample.biome > 0.55 && absCurv < 0.0075 && Math.sin(s * 0.025) > 0.2) {
        const wallSide = -1;
        const lat = wallSide * (ROAD_MESH_HALF_WIDTH + 1.38);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = roadElevationAt(sample, wallSide * ROAD_MESH_HALF_WIDTH);
        pushTransform(stoneWallMats, wx, wy - 0.28, wz, 1, 1, 1, roadYaw, roadPitch, 0);
      }
    }

    // Curve chevron signs on sharp outer bends (spaced every 16 m)
    for (let s = sStart + 8; s < sEnd; s += 16) {
      const sample = sampleRoad(s);
      if (Math.abs(sample.curvature) > 0.0078) {
        const outerSide = sample.curvature > 0 ? -1 : 1;
        const lat = outerSide * (ROAD_MESH_HALF_WIDTH + 0.72);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = roadElevationAt(sample, lat);
        const signYaw = Math.atan2(-sample.tangent.x, -sample.tangent.z);
        pushTransform(chevronMats, wx, wy - 0.05, wz, 1, 1, 1, signYaw);
      }
    }

    // Roadside kilometer marker stones every 100 m along the right verge
    const firstKm = Math.ceil(Math.max(0, sStart) / 100) * 100;
    for (let s = firstKm; s < sEnd; s += 100) {
      const sample = sampleRoad(s);
      const lat = ROAD_MESH_HALF_WIDTH + 0.52;
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = roadElevationAt(sample, lat);
      const yaw = Math.atan2(-sample.tangent.x, -sample.tangent.z);
      pushTransform(kmStoneMats, wx, wy - 0.04, wz, 1, 1, 1, yaw);
    }

    // Roadside reflector bollards where no guardrail stands
    for (let s = sStart + 8; s < sEnd; s += 26) {
      const sample = sampleRoad(s);
      const absCurv = Math.abs(sample.curvature);
      const guardrailSide = absCurv > 0.0042 ? (sample.curvature > 0 ? -1 : 1) : 0;
      for (const side of [-1, 1]) {
        if (side === guardrailSide) continue;
        const lat = side * (ROAD_MESH_HALF_WIDTH + 0.18);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = roadElevationAt(sample, lat);
        pushTransform(bollardMats, wx, wy - 0.04, wz, 1, 1, 1, 0);
      }
    }

    // --- 7. Rustic wooden pasture fence posts + wires along Meadow right edge ---
    const postSpacing = 5.5;
    let prevTop: THREE.Vector3 | null = null;
    let prevMid: THREE.Vector3 | null = null;
    for (let s = sStart; s < sEnd + 0.01; s += postSpacing) {
      const sample = sampleRoad(s);
      if (sample.biome < 0.58) {
        const lat = ROAD_HALF_WIDTH + 1.45;
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = terrainHeight(s, lat, wx, wz);
        const h = 1.48 + (rand() - 0.5) * 0.14;
        pushTransform(
          fenceMats,
          wx,
          wy - 0.1,
          wz,
          1.75,
          h,
          1.75,
          rand() * Math.PI * 2,
          (rand() - 0.5) * 0.06,
          (rand() - 0.5) * 0.06,
        );
        const top = new THREE.Vector3(wx, wy + h * 0.78, wz);
        const mid = new THREE.Vector3(wx, wy + h * 0.44, wz);
        if (prevTop && prevMid) {
          fenceWireVerts.push(
            prevTop.x, prevTop.y, prevTop.z, top.x, top.y, top.z,
            prevMid.x, prevMid.y, prevMid.z, mid.x, mid.y, mid.z,
          );
        }
        prevTop = top;
        prevMid = mid;
      } else {
        prevTop = null;
        prevMid = null;
      }
    }

    const addInstanced = (
      parent: THREE.Group,
      mats: THREE.Matrix4[],
      asset: PropAsset,
      castShadow: boolean,
    ) => {
      if (mats.length === 0) return;
      for (const prim of asset) {
        const inst = new THREE.InstancedMesh(prim.geometry, prim.material, mats.length);
        for (let i = 0; i < mats.length; i++) inst.setMatrixAt(i, mats[i]);
        inst.instanceMatrix.needsUpdate = true;
        inst.castShadow = castShadow;
        inst.receiveShadow = true;
        computeInstancedBounds(inst);
        if (castShadow) shadowCasters.push(inst);
        parent.add(inst);
      }
    };

    addInstanced(nearGroup, pineMatsV0, this.assets.models.pineV0, true);
    addInstanced(nearGroup, pineMatsV1, this.assets.models.pineV1, true);
    addInstanced(nearGroup, pineMatsV2, this.assets.models.pineV2, true);
    addInstanced(nearGroup, larchMatsV0, this.assets.models.larchV0, true);
    addInstanced(nearGroup, larchMatsV1, this.assets.models.larchV1, true);
    addInstanced(nearGroup, oakMats, this.assets.models.oakLod0, true);
    addInstanced(nearGroup, saplingMats, this.assets.models.pineLod1, true);
    addInstanced(nearGroup, fernMats, this.assets.models.fern, false);
    addInstanced(nearGroup, shrubMats, this.assets.models.shrub, true);
    addInstanced(nearGroup, branchMats, this.assets.models.dryBranch, true);
    addInstanced(nearGroup, debrisMats, this.assets.models.barkDebris, false);
    addInstanced(nearGroup, stumpMats, this.assets.models.treeStump, true);
    addInstanced(nearGroup, rockMats, this.assets.models.rock, true);
    addInstanced(nearGroup, rockMossMats, this.assets.models.rockMoss, true);
    addInstanced(nearGroup, guardrailMats, this.guardrailAsset, true);
    addInstanced(nearGroup, stoneWallMats, this.stoneWallAsset, true);
    addInstanced(nearGroup, chevronMats, this.chevronSignAsset, true);
    addInstanced(nearGroup, kmStoneMats, this.kmStoneAsset, true);
    addInstanced(nearGroup, bollardMats, this.bollardAsset, true);
    addInstanced(nearGroup, fenceMats, this.assets.models.fencePost, true);

    addInstanced(farGroup, pineMatsAll, this.assets.models.pineLod1, false);
    addInstanced(farGroup, larchMatsAll, this.assets.models.larchLod1, false);
    addInstanced(farGroup, oakMats, this.assets.models.oakLod1, false);
    addInstanced(farGroup, rockMats, this.assets.models.rock, false);
    addInstanced(farGroup, rockMossMats, this.assets.models.rockMoss, false);
    addInstanced(farGroup, guardrailMats, this.guardrailAsset, false);
    addInstanced(farGroup, stoneWallMats, this.stoneWallAsset, false);
    addInstanced(farGroup, bollardMats, this.bollardAsset, false);
    addInstanced(farGroup, fenceMats, this.assets.models.fencePost, false);

    if (fenceWireVerts.length > 0) {
      const wireGeo = new THREE.BufferGeometry();
      wireGeo.setAttribute('position', new THREE.Float32BufferAttribute(fenceWireVerts, 3));
      wireGeo.computeBoundingSphere();
      geometries.push(wireGeo);
      const wires = new THREE.LineSegments(wireGeo, this.wireMaterial);
      nearGroup.add(wires);
    }
  }

  public dispose(): void {
    this.reset();
    this.roadMaterial.dispose();
    this.terrainMaterial.dispose();
    this.wireMaterial.dispose();
    for (const asset of [
      this.bollardAsset,
      this.guardrailAsset,
      this.stoneWallAsset,
      this.chevronSignAsset,
      this.kmStoneAsset,
    ]) {
      for (const p of asset) {
        p.geometry.dispose();
        p.material.dispose();
      }
    }
  }
}
