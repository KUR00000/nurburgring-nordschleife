import * as THREE from 'three/webgpu';
import {
  clamp,
  dot,
  float,
  max,
  mix,
  normalWorld,
  positionWorld,
  pow,
  sin,
  smoothstep,
  texture,
  vec2,
  vec3,
} from 'three/tsl';
import { fbm2D, seededRandom } from '../road/spline';
import type { LoadedAssets } from './AssetBank';
import { ForestImpostors, type ImpostorTreePlacement } from './ForestImpostors';
import { ValleyMist } from './ValleyMist';
import { cloudShadowMask, sunDirUniform } from './tslShared';

function ridgedFbm(x: number, z: number, octaves = 5): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let weight = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    const n = fbm2D(x * freq, z * freq, 1);
    let signal = 1.0 - Math.abs(n * 2.0 - 1.0);
    signal = signal * signal * weight;
    weight = Math.max(0.25, Math.min(1.0, signal * 1.85));
    sum += signal * amp;
    norm += amp;
    amp *= 0.5;
    freq *= 2.08;
  }
  return sum / Math.max(1e-5, norm);
}

/** Shared deterministic height evaluator for mid-ground forested ridges so 4,800 impostors sit EXACTLY on the slope! */
function midRidgeHeight(x: number, z: number, radius: number, height: number, seedOffset: number): number {
  const nx = x / radius;
  const nz = z / (radius * 0.72);
  const r = Math.hypot(nx, nz);
  if (r >= 1.0) return -18;
  const falloff = Math.pow(Math.max(0, 1.0 - r), 1.15);
  const n = ridgedFbm(x * 0.008 + seedOffset, z * 0.008 - seedOffset * 0.5, 4);
  const soft = fbm2D(x * 0.015 + seedOffset * 2, z * 0.015, 2);
  return -18 + falloff * (height * (0.48 + n * 0.42 + soft * 0.25) + 18);
}

/**
 * Towering Dolomite twin-spire limestone massif fronted by:
 *  - 2 layered mid-ground forested alpine ridges bridging seamlessly from the road chunks
 *  - A rolling forested valley apron closing the bare-brown center gap completely
 *  - 4,800 6x6 Hemisphere Octahedral Impostor conifers (3,700 spruce + 1,100 golden larch)
 *    rendered in just 2 draw calls total!
 */
export class DistantPeaks {
  public readonly group = new THREE.Group();

  constructor(assets: LoadedAssets) {
    // 1. Distant Hero Dolomite twin-spire massif + flanking ranges
    const heroPeak = this.createAlpineMassif(460, 355, 140, 140, 0.0085, assets, true);
    heroPeak.position.set(18, -46, -910);
    heroPeak.rotation.y = 0.25;
    this.group.add(heroPeak);

    const leftMassif = this.createAlpineMassif(520, 260, 84, 84, 0.007, assets, false);
    leftMassif.position.set(-510, -56, -860);
    leftMassif.rotation.y = 0.95;
    this.group.add(leftMassif);

    const rightMassif = this.createAlpineMassif(500, 240, 84, 84, 0.0072, assets, false);
    rightMassif.position.set(500, -58, -850);
    rightMassif.rotation.y = -0.75;
    this.group.add(rightMassif);

    // 2. Layered mid-ground forested alpine mountain ridges bridging road terrain -> Dolomites!
    const ridgeConfigs = [
      { cx: -265, cy: -30, cz: -410, radius: 290, height: 112, seed: 3.1 },
      { cx: 280, cy: -34, cz: -480, radius: 310, height: 122, seed: -5.4 },
      { cx: 18, cy: -32, cz: -590, radius: 360, height: 78, seed: 9.7 },
    ];
    for (const rc of ridgeConfigs) {
      const ridgeMesh = this.createMidRidge(rc.radius, rc.height, rc.seed, assets);
      ridgeMesh.position.set(rc.cx, rc.cy, rc.cz);
      this.group.add(ridgeMesh);
    }

    // 3. Populate 4,800 Octahedral Impostor conifers (spruce + fiery golden autumn larch!)
    const rand = seededRandom(7773);
    const spruceList: ImpostorTreePlacement[] = [];
    const larchList: ImpostorTreePlacement[] = [];

    const pushImpostor = (x: number, y: number, z: number, h: number, isLarch: boolean) => {
      const p: ImpostorTreePlacement = {
        x,
        y: y - 1.2,
        z,
        height: h,
        width: h * (isLarch ? 0.62 : 0.68) * (0.9 + rand() * 0.22),
        yaw: rand() * Math.PI * 2,
        seed: rand() * 100.0,
      };
      if (isLarch) larchList.push(p);
      else spruceList.push(p);
    };

    // Valley floor forest carpet closing the center bare-brown horizon gap completely!
    for (let i = 0; i < 2400; i++) {
      const tz = -135 - Math.pow(rand(), 0.85) * 580;
      const spreadX = 240 + Math.abs(tz + 135) * 0.85;
      const tx = (rand() - 0.5) * spreadX + 16;
      const ridgeBase = midRidgeHeight(tx - 18, tz + 590, 360, 78, 9.7) - 32;
      const valleySlope = -38 + Math.max(0, (Math.abs(tx - 16) - 60) * 0.14);
      const y = Math.max(valleySlope, ridgeBase);
      if (y > 68) continue;
      const h = 28 + rand() * 26;
      pushImpostor(tx, y, tz, h, rand() < 0.24);
    }

    // Trees clothing the left & right mid-ground forested mountain ridges!
    for (let rIdx = 0; rIdx < 2; rIdx++) {
      const rc = ridgeConfigs[rIdx];
      for (let i = 0; i < 1200; i++) {
        const lx = (rand() - 0.5) * rc.radius * 1.7;
        const lz = (rand() - 0.5) * rc.radius * 1.3;
        const hLocal = midRidgeHeight(lx, lz, rc.radius, rc.height, rc.seed);
        if (hLocal <= -14 || hLocal > rc.height * 0.82) continue;
        const h = 22 + rand() * 22;
        pushImpostor(rc.cx + lx, rc.cy + hLocal, rc.cz + lz, h, rand() < 0.24);
      }
    }

    const spruceImp = new ForestImpostors(
      spruceList,
      assets.textures.impostorSpruceAlbedo,
      assets.textures.impostorSpruceNor,
      false,
    );
    const larchImp = new ForestImpostors(
      larchList,
      assets.textures.impostorLarchAlbedo,
      assets.textures.impostorLarchNor,
      true,
    );
    const valleyMist = new ValleyMist();
    this.group.add(spruceImp.mesh, larchImp.mesh, valleyMist.mesh);
  }

  private createMidRidge(
    radius: number,
    height: number,
    seedOffset: number,
    assets: LoadedAssets,
  ): THREE.Mesh {
    const geo = new THREE.PlaneGeometry(radius * 2, radius * 1.5, 48, 36);
    geo.rotateX(-Math.PI / 2);

    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      pos.setY(i, midRidgeHeight(x, z, radius, height, seedOffset));
    }
    geo.computeVertexNormals();

    const mat = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.grassNor,
      normalScale: new THREE.Vector2(1.1, 1.1),
      roughness: 0.96,
      diffuseRoughness: 0.92,
      metalness: 0.0,
    });
    const forestUV = positionWorld.xz.mul(0.024);
    const forestCol = texture(assets.textures.forestDiff, forestUV).rgb.mul(vec3(0.42, 0.56, 0.28));
    const grassCol = texture(assets.textures.grass, forestUV.mul(1.2)).rgb.mul(vec3(0.32, 0.48, 0.16));
    const slopeRock = smoothstep(float(0.76), float(0.48), normalWorld.y);
    const rockCol = texture(assets.textures.cliffDiff, positionWorld.xz.mul(0.02)).rgb.mul(vec3(0.78, 0.80, 0.86));
    mat.colorNode = mix(mix(grassCol, forestCol, float(0.55)), rockCol, slopeRock).mul(
      cloudShadowMask(positionWorld.xz),
    );

    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    return mesh;
  }

  private createAlpineMassif(
    radius: number,
    height: number,
    segX: number,
    segZ: number,
    noiseScale: number,
    assets: LoadedAssets,
    isHero: boolean,
  ): THREE.Mesh {
    const geo = new THREE.PlaneGeometry(radius * 2, radius * 2, segX, segZ);
    geo.rotateX(-Math.PI / 2);

    const pos = geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const z = pos.getZ(i);
      const nx = x / radius;
      const nz = z / radius;
      const r = Math.hypot(nx, nz * (isHero ? 1.15 : 1.0));

      if (r >= 1.0) {
        pos.setY(i, -18);
        continue;
      }

      const falloff = Math.pow(Math.max(0, 1.0 - r), isHero ? 0.88 : 1.05);
      const ridgeMain = ridgedFbm(x * noiseScale + 7.4, z * noiseScale - 3.1, 5);
      const ridgeFine = ridgedFbm(x * noiseScale * 2.4 - 11.2, z * noiseScale * 2.4 + 4.8, 3);
      const gully = Math.pow(Math.abs(Math.sin(x * 0.038 + fbm2D(x * 0.02, z * 0.02, 2) * 3.8)), 0.75);
      const strata = Math.sin((falloff * height + ridgeMain * 40) * 0.22) * 2.2;

      let h = falloff * (height * 0.56 + ridgeMain * height * 0.56 + ridgeFine * 36.0);
      h -= (1.0 - gully) * falloff * (isHero ? 26.0 : 14.0);
      h += strata * falloff;

      if (isHero) {
        const subPeak = Math.exp(-((nx + 0.34) ** 2 + (nz - 0.05) ** 2) * 9.5) * height * 0.28;
        h += subPeak;
      }

      pos.setY(i, Math.max(-18, h));
    }

    geo.computeVertexNormals();
    const uvAttr = geo.attributes.uv as THREE.BufferAttribute;
    for (let i = 0; i < uvAttr.count; i++) {
      uvAttr.setXY(i, uvAttr.getX(i) * 14.0, uvAttr.getY(i) * 14.0);
    }
    uvAttr.needsUpdate = true;

    const mat = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.cliffNor,
      normalScale: new THREE.Vector2(2.4, 2.4),
      roughnessMap: assets.textures.cliffRough,
      roughness: 0.92,
      diffuseRoughness: 0.92,
      metalness: 0.0,
    });

    const rockUV = vec2(
      positionWorld.x.add(positionWorld.z.mul(0.35)).mul(0.0085),
      positionWorld.y.mul(0.011),
    );
    const rockSample = texture(assets.textures.cliffDiff, rockUV).rgb;
    const rockLuma = dot(rockSample, vec3(0.2126, 0.7152, 0.0722));
    const coolRock = mix(vec3(rockLuma), rockSample, float(0.28)).mul(vec3(0.95, 0.98, 1.12));

    const forestCol = texture(assets.textures.grass, positionWorld.xz.mul(0.018)).rgb.mul(
      vec3(0.22, 0.34, 0.14),
    );

    const treeLine = smoothstep(
      float(50.0),
      float(118.0),
      positionWorld.y.add(sin(positionWorld.x.mul(0.028)).mul(22.0)),
    );
    const cliffFace = smoothstep(float(0.84), float(0.56), normalWorld.y);
    const rockMix = clamp(treeLine.max(cliffFace), float(0.0), float(1.0));
    const baseAlbedo = mix(forestCol, coolRock, rockMix);
    const highMask = smoothstep(float(205.0), float(270.0), positionWorld.y).mul(
      smoothstep(float(0.52), float(0.86), normalWorld.y),
    );
    mat.colorNode = mix(baseAlbedo, vec3(0.96, 0.90, 0.88), highMask.mul(0.55)).mul(
      cloudShadowMask(positionWorld.xz),
    );

    // Dramatic Golden Hour Dolomite Alpenglow hitting upper sun-facing cliff faces
    const sunFacing = pow(max(float(0.0), dot(normalWorld, sunDirUniform)), float(1.65));
    const alpenglowMask = smoothstep(float(75.0), float(220.0), positionWorld.y).mul(rockMix);
    mat.emissiveNode = vec3(1.15, 0.44, 0.16).mul(sunFacing).mul(alpenglowMask).mul(0.52);

    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    return mesh;
  }

  public update(playerPos: THREE.Vector3): void {
    this.group.position.set(playerPos.x * 0.93, playerPos.y * 0.85, playerPos.z);
  }
}
