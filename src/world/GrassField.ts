import * as THREE from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  cos,
  dot,
  float,
  max,
  mix,
  normalLocal,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  sin,
  smoothstep,
  texture,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import {
  getActiveTrack,
  seededRandom,
} from '../road/nordschleife';
import type { QualityLevel } from './SkyAndLighting';
import { aeroSlipstreamPush, grassTone, meadowWave, sunDirUniform, vehiclePosUniform } from './tslShared';

const MAX_TUFTS = 18000;
const MAX_NEAR_SHADOW_TUFTS = 2200;
const REBUILD_STEP_M = 12.0;

/**
 * Textured 5-strain HDR botanical 3D grass + alpine wildflower field:
 *  - Strain 0: Lush Alpine Meadow Fescue
 *  - Strain 1: Tall Golden Wild Oat / Rye (backlit golden seedheads)
 *  - Strain 2: Broad Forest Sedge (dark mossy understory)
 *  - Strain 3: Dry Alpine Bentgrass (warm honey-ochre shoulder grass)
 *  - Strain 4: Alpine Daisy & Golden Buttercup Wildflower Clover
 *
 * Includes a dedicated near-camera shadow-casting ring (`nearShadowMesh`) so
 * foreground grass blades cast fine dark micro-shadows onto the gravel shoulder & soil!
 */
export class GrassField {
  public readonly group = new THREE.Group();
  public readonly mesh: THREE.InstancedMesh;
  public readonly nearShadowMesh: THREE.InstancedMesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly nearGeometry: THREE.BufferGeometry;
  private readonly material: THREE.MeshSSSNodeMaterial;
  private readonly posAttr: THREE.InstancedBufferAttribute;
  private readonly metaAttr: THREE.InstancedBufferAttribute;
  private readonly strainAttr: THREE.InstancedBufferAttribute;
  private readonly nearPosAttr: THREE.InstancedBufferAttribute;
  private readonly nearMetaAttr: THREE.InstancedBufferAttribute;
  private readonly nearStrainAttr: THREE.InstancedBufferAttribute;
  private readonly posData = new Float32Array(MAX_TUFTS * 3);
  private readonly metaData = new Float32Array(MAX_TUFTS * 4);
  private readonly strainData = new Float32Array(MAX_TUFTS);
  private readonly nearPosData = new Float32Array(MAX_NEAR_SHADOW_TUFTS * 3);
  private readonly nearMetaData = new Float32Array(MAX_NEAR_SHADOW_TUFTS * 4);
  private readonly nearStrainData = new Float32Array(MAX_NEAR_SHADOW_TUFTS);
  private lastBuildS = Number.NaN;
  private activeCount = 13500;
  private activeNearCount = 1600;

  constructor(
    grassStrainsAtlas: THREE.DataTexture,
    grassStrainsNor: THREE.DataTexture,
    quality: QualityLevel = 'High',
  ) {
    this.group.name = 'hdr_grass_wildflower_system';
    this.geometry = GrassField.createCrossedCardGeometry();
    this.nearGeometry = GrassField.createCrossedCardGeometry();

    this.posAttr = new THREE.InstancedBufferAttribute(this.posData, 3);
    this.metaAttr = new THREE.InstancedBufferAttribute(this.metaData, 4);
    this.strainAttr = new THREE.InstancedBufferAttribute(this.strainData, 1);
    this.geometry.setAttribute('aBladePos', this.posAttr);
    this.geometry.setAttribute('aBladeMeta', this.metaAttr);
    this.geometry.setAttribute('aBladeStrain', this.strainAttr);

    this.nearPosAttr = new THREE.InstancedBufferAttribute(this.nearPosData, 3);
    this.nearMetaAttr = new THREE.InstancedBufferAttribute(this.nearMetaData, 4);
    this.nearStrainAttr = new THREE.InstancedBufferAttribute(this.nearStrainData, 1);
    this.nearGeometry.setAttribute('aBladePos', this.nearPosAttr);
    this.nearGeometry.setAttribute('aBladeMeta', this.nearMetaAttr);
    this.nearGeometry.setAttribute('aBladeStrain', this.nearStrainAttr);

    const aBladePos = attribute('aBladePos', 'vec3');
    const aBladeMeta = attribute('aBladeMeta', 'vec4'); // x=yaw, y=height, z=width, w=seed
    const aBladeStrain = attribute('aBladeStrain', 'float'); // 0..4 (5 strains!)
    const bladeUV = uv();
    const tipT = bladeUV.y.clamp(0.0, 1.0);

    // 5-column quadrant slice inside the 1280x1024 HDR grass + wildflower atlas
    const atlasUV = vec2(
      bladeUV.x.mul(0.196).add(aBladeStrain.mul(0.20)).add(0.002),
      bladeUV.y,
    );
    const atlasSample = texture(grassStrainsAtlas, atlasUV);

    const yaw = aBladeMeta.x;
    const hScale = aBladeMeta.y;
    const wScale = aBladeMeta.z;
    const seed = aBladeMeta.w;

    const cY = cos(yaw);
    const sY = sin(yaw);

    // Distance sink-fade pushed farther back so mid-ground slopes stay lush & textured
    const camDist = aBladePos.sub(cameraPosition).length();
    const distFade = float(1.0).sub(smoothstep(float(58.0), float(128.0), camDist));
    const effectiveH = hScale.mul(mix(float(0.06), float(1.0), distFade));
    const sinkY = float(1.0).sub(distFade).mul(-0.22);

    const lx = positionLocal.x.mul(wScale);
    const ly = positionLocal.y.mul(effectiveH).add(sinkY);
    const lz = positionLocal.z.mul(wScale);

    const rx = lx.mul(cY).sub(lz.mul(sY));
    const rz = lx.mul(sY).add(lz.mul(cY));

    const wave = meadowWave(aBladePos.xz, seed);
    const bendAmt = pow(tipT, float(1.75)).mul(effectiveH).mul(0.30);

    // Vehicle-reactive grass bending + trailing aerodynamic slipstream wake cone (Feature #9)
    const dXZ = aBladePos.xz.sub(vehiclePosUniform.xz);
    const dLen = dXZ.length().max(0.001);
    const carPush = smoothstep(float(2.6), float(0.45), dLen).mul(pow(tipT, float(1.4)));
    const pushDir = dXZ.div(dLen);
    const wakePush = aeroSlipstreamPush(aBladePos, 0.92).mul(pow(tipT, float(1.55)));

    const wx = rx.add(wave.mul(bendAmt)).add(pushDir.x.mul(carPush).mul(0.48)).add(wakePush.x);
    const wz = rz.add(wave.mul(bendAmt).mul(0.64)).add(pushDir.y.mul(carPush).mul(0.48)).add(wakePush.z);
    const wy = ly.sub(wave.abs().mul(bendAmt).mul(0.20)).sub(carPush.mul(0.26)).add(wakePush.y);

    const nRot = vec3(
      normalLocal.x.mul(cY).sub(normalLocal.z.mul(sY)),
      normalLocal.y,
      normalLocal.x.mul(sY).add(normalLocal.z.mul(cY)),
    );
    const grassNormal = normalize(mix(nRot, vec3(0.0, 1.0, 0.0), float(0.72)));

    const worldTone = grassTone(aBladePos.xz);
    const rootAO = mix(float(0.20), float(1.15), smoothstep(float(0.0), float(0.92), tipT));
    const colorVar = mix(float(0.84), float(1.18), sin(seed.mul(17.3)).mul(0.5).add(0.5));
    // Preserve Wild Oat (1), Dry Bent (3), AND crisp white/gold wildflowers (4)!
    const isWildflower = smoothstep(float(3.5), float(3.9), aBladeStrain);
    const isGolden = smoothstep(float(0.5), float(1.5), aBladeStrain).mul(
      float(1.0).sub(smoothstep(float(1.5), float(2.5), aBladeStrain)).add(
        smoothstep(float(2.5), float(3.5), aBladeStrain),
      ),
    );
    const baseGrassTint = mix(
      worldTone.mul(4.8).add(vec3(0.08, 0.22, 0.06)),
      vec3(0.56, 0.64, 0.34),
      isGolden.mul(0.42),
    );
    const strainTint = mix(baseGrassTint, vec3(0.90, 0.92, 0.86), isWildflower.mul(0.72));
    const baseColor = atlasSample.rgb.mul(strainTint).mul(rootAO).mul(colorVar);

    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const backLit = pow(max(float(0.0), dot(viewDir, sunDirUniform.negate())), float(2.5));
    const rimGlow = vec3(0.20, 0.32, 0.12)
      .mul(backLit.mul(0.55).add(0.06))
      .mul(pow(tipT, float(1.4)))
      .mul(atlasSample.rgb.max(vec3(0.06)));

    this.material = new THREE.MeshSSSNodeMaterial({
      normalMap: grassStrainsNor,
      normalScale: new THREE.Vector2(0.9, 0.9),
      roughness: 0.46,
      metalness: 0.0,
      diffuseRoughness: 0.62,
      clearcoat: 0.38,
      clearcoatRoughness: 0.25,
      envMapIntensity: 0.95,
      alphaTest: 0.34,
      transparent: false,
      depthWrite: true,
      side: THREE.DoubleSide,
      shadowSide: THREE.DoubleSide,
    });
    this.material.thicknessColorNode = vec3(0.92, 0.62, 0.16);
    this.material.thicknessDistortionNode = float(0.22);
    this.material.thicknessAmbientNode = float(0.04);
    this.material.thicknessAttenuationNode = float(0.35);
    this.material.thicknessPowerNode = float(2.8);
    this.material.thicknessScaleNode = float(0.55);
    this.material.positionNode = aBladePos.add(vec3(wx, wy, wz));
    this.material.normalNode = grassNormal;
    this.material.colorNode = baseColor;
    this.material.opacityNode = atlasSample.a;
    this.material.emissiveNode = rimGlow.mul(0.28);

    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, MAX_TUFTS);
    this.mesh.name = 'hdr_grass_strains_field';
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = true;

    this.nearShadowMesh = new THREE.InstancedMesh(
      this.nearGeometry,
      this.material,
      MAX_NEAR_SHADOW_TUFTS,
    );
    this.nearShadowMesh.name = 'hdr_grass_near_shadow_ring';
    this.nearShadowMesh.frustumCulled = false;
    this.nearShadowMesh.castShadow = true;
    this.nearShadowMesh.receiveShadow = true;

    const identity = new THREE.Matrix4();
    for (let i = 0; i < MAX_TUFTS; i++) this.mesh.setMatrixAt(i, identity);
    for (let i = 0; i < MAX_NEAR_SHADOW_TUFTS; i++) this.nearShadowMesh.setMatrixAt(i, identity);
    this.mesh.instanceMatrix.needsUpdate = true;
    this.nearShadowMesh.instanceMatrix.needsUpdate = true;

    this.group.add(this.mesh, this.nearShadowMesh);
    this.setQuality(quality);
  }

  public setQuality(quality: QualityLevel): void {
    switch (quality) {
      case 'Ultra':
        this.activeCount = 18000;
        this.activeNearCount = 2200;
        break;
      case 'High':
        this.activeCount = 13500;
        this.activeNearCount = 1600;
        break;
      case 'Medium':
        this.activeCount = 8000;
        this.activeNearCount = 0;
        break;
      case 'Low':
        this.activeCount = 3500;
        this.activeNearCount = 0;
        break;
    }
    this.mesh.count = this.activeCount;
    this.nearShadowMesh.count = this.activeNearCount;
    this.nearShadowMesh.visible = this.activeNearCount > 0;
    this.lastBuildS = Number.NaN;
  }

  public update(playerS: number): void {
    if (
      !Number.isNaN(this.lastBuildS) &&
      Math.abs(playerS - this.lastBuildS) < REBUILD_STEP_M
    ) {
      return;
    }

    const anchorS = Math.floor(playerS / REBUILD_STEP_M) * REBUILD_STEP_M;
    this.lastBuildS = anchorS;

    // 1. Main dense 144m grass + wildflower carpet hugging the real Nordschleife verge
    const track = getActiveTrack();
    const sMin = anchorS - 20;
    const sMax = anchorS + 124;
    const stepLen = 12.0;
    let cursor = 0;
    const totalNeeded = this.activeCount;
    const cellCount = Math.ceil((sMax - sMin) / stepLen);
    const perCell = Math.ceil(totalNeeded / cellCount);

    for (let cellIdx = 0; cellIdx < cellCount && cursor < totalNeeded; cellIdx++) {
      const cStart = sMin + cellIdx * stepLen;
      const cellKey = Math.round(track.wrapS(cStart) / stepLen);
      const rand = seededRandom(cellKey * 73856093 + 19349663);

      for (let i = 0; i < perCell && cursor < totalNeeded; i++) {
        const s = track.wrapS(cStart + rand() * stepLen);
        const sample = track.sampleRoad(s);
        if (sample.bridge > 0.35) continue;

        const side = rand() < 0.5 ? -1 : 1;
        const u = rand();
        let edgeOffset: number;
        if (u < 0.58) edgeOffset = 0.25 + Math.pow(rand(), 1.32) * 4.5;
        else if (u < 0.87) edgeOffset = 4.2 + rand() * 8.2;
        else edgeOffset = 11.8 + rand() * 14.5;

        const lat = side * (sample.halfWidth + edgeOffset);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = track.terrainHeightAtRoad(s, lat, wx, wz);
        const lc = track.sampleLandcover(wx, wz);

        // Short vibrant emerald mowed verge vs taller wild unmowed meadow/pasture!
        const isCut = edgeOffset < 5.5 || lc.grassClass > 0.78;
        const sr = rand();
        let strain: number;
        if (isCut) {
          strain = sr < 0.78 ? 0 : sr < 0.94 ? 2 : 3;
        } else {
          strain = sr < 0.42 ? 0 : sr < 0.62 ? 1 : sr < 0.84 ? 2 : 3;
        }

        const height = isCut ? 0.14 + rand() * 0.12 : 0.44 + rand() * 0.36;
        const width = isCut ? 0.64 + rand() * 0.28 : 0.74 + rand() * 0.38;

        this.posData[cursor * 3] = wx;
        this.posData[cursor * 3 + 1] = wy - 0.05;
        this.posData[cursor * 3 + 2] = wz;
        this.metaData[cursor * 4] = rand() * Math.PI * 2;
        this.metaData[cursor * 4 + 1] = height;
        this.metaData[cursor * 4 + 2] = width;
        this.metaData[cursor * 4 + 3] = rand() * 100.0;
        this.strainData[cursor] = strain;
        cursor++;
      }
    }

    for (let i = cursor; i < totalNeeded; i++) {
      this.posData[i * 3 + 1] = -9999;
      this.metaData[i * 4 + 1] = 0;
    }

    // 2. Dedicated 28m foreground shadow-casting grass ring hugging the kerb/verge!
    let nearCursor = 0;
    const nearRand = seededRandom(Math.round(track.wrapS(anchorS)) * 31337 + 911);
    for (let i = 0; i < this.activeNearCount; i++) {
      const s = track.wrapS(anchorS - 4 + nearRand() * 34);
      const sample = track.sampleRoad(s);
      if (sample.bridge > 0.35) continue;

      const side = nearRand() < 0.5 ? -1 : 1;
      const edgeOffset = 0.22 + Math.pow(nearRand(), 1.45) * 4.2;
      const lat = side * (sample.halfWidth + edgeOffset);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = track.terrainHeightAtRoad(s, lat, wx, wz);
      const sr = nearRand();
      const strain = sr < 0.42 ? 0 : sr < 0.72 ? 3 : sr < 0.88 ? 4 : 1;
      const height = 0.38 + nearRand() * 0.32;

      this.nearPosData[nearCursor * 3] = wx;
      this.nearPosData[nearCursor * 3 + 1] = wy - 0.04;
      this.nearPosData[nearCursor * 3 + 2] = wz;
      this.nearMetaData[nearCursor * 4] = nearRand() * Math.PI * 2;
      this.nearMetaData[nearCursor * 4 + 1] = height;
      this.nearMetaData[nearCursor * 4 + 2] = 0.74 + nearRand() * 0.32;
      this.nearMetaData[nearCursor * 4 + 3] = nearRand() * 100.0;
      this.nearStrainData[nearCursor] = strain;
      nearCursor++;
    }
    for (let i = nearCursor; i < this.activeNearCount; i++) {
      this.nearPosData[i * 3 + 1] = -9999;
      this.nearMetaData[i * 4 + 1] = 0;
    }

    this.posAttr.needsUpdate = true;
    this.metaAttr.needsUpdate = true;
    this.strainAttr.needsUpdate = true;
    this.nearPosAttr.needsUpdate = true;
    this.nearMetaAttr.needsUpdate = true;
    this.nearStrainAttr.needsUpdate = true;
  }

  private static createCrossedCardGeometry(): THREE.BufferGeometry {
    const positions: number[] = [];
    const normals: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];

    const angles = [0, Math.PI / 3, (2 * Math.PI) / 3];
    const segs = 2;
    let vCursor = 0;

    for (const ang of angles) {
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const halfW = 0.48;
      const curveSign = ang === 0 ? 1 : ang < 2 ? -0.8 : 0.7;

      for (let s = 0; s <= segs; s++) {
        const t = s / segs;
        const y = t;
        const arch = 0.14 * t * t * curveSign;
        const nx = -sa * 0.28;
        const nz = ca * 0.28;

        positions.push(
          -ca * halfW - sa * arch, y, -sa * halfW + ca * arch,
          ca * halfW - sa * arch, y, sa * halfW + ca * arch,
        );
        normals.push(nx, 0.94, nz, nx, 0.94, nz);
        uvs.push(0, t, 1, t);
      }

      for (let s = 0; s < segs; s++) {
        const i0 = vCursor + s * 2;
        indices.push(i0, i0 + 1, i0 + 2, i0 + 1, i0 + 3, i0 + 2);
      }
      vCursor += (segs + 1) * 2;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    return geo;
  }

  public dispose(): void {
    this.geometry.dispose();
    this.nearGeometry.dispose();
    this.material.dispose();
  }
}
