import * as THREE from 'three/webgpu';
import {
  abs,
  clamp,
  float,
  mix,
  normalWorld,
  positionWorld,
  smoothstep,
  texture,
  vec2,
  vec3,
} from 'three/tsl';
import { fbm2D, NordschleifeTrack, seededRandom } from '../road/nordschleife';
import type { LoadedAssets } from './AssetBank';
import { ForestImpostors, type ImpostorTreePlacement } from './ForestImpostors';
import { cloudShadowMask, grassTone } from './tslShared';

/**
 * Full 7.6 km × 7.6 km real EU-DEM 25m Eifel Mountain terrain surrounding the
 * Nürburgring Nordschleife, extended to a 24 km × 24 km horizon skirt and clothed
 * in 18,000+ OSM-accurate Octahedral Forest Impostors (2 draw calls total!).
 */
export class EifelWorld {
  public readonly group = new THREE.Group();

  constructor(track: NordschleifeTrack, assets: LoadedAssets) {
    this.group.name = 'eifel_world';

    // DataTexture encoding granular RGBA OSM landcover (R=conifer, G=deciduous, B=bush, A=grassClass)
    const landcoverTex = new THREE.DataTexture(
      track.landcover,
      track.demRes,
      track.demRes,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    landcoverTex.minFilter = THREE.LinearFilter;
    landcoverTex.magFilter = THREE.LinearFilter;
    landcoverTex.wrapS = THREE.ClampToEdgeWrapping;
    landcoverTex.wrapT = THREE.ClampToEdgeWrapping;
    landcoverTex.flipY = false;
    landcoverTex.needsUpdate = true;

    const demOriginX = track.demOriginX;
    const demOriginZ = track.demOriginZ;
    const demSize = track.demSizeM;

    // Rich Moody Eifel Mountain ground shader blending generated emerald grassland,
    // blue-emerald Norway spruce canopy, and amber/russet early-autumn deciduous canopy!
    const eifelMat = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.eifelGrassNor,
      normalScale: new THREE.Vector2(1.4, 1.4),
      roughness: 0.72,
      diffuseRoughness: 0.78,
      clearcoat: 0.18,
      clearcoatRoughness: 0.48,
      envMapIntensity: 0.65,
      metalness: 0.0,
    });

    const xz = positionWorld.xz;
    const demUV = vec2(
      clamp(xz.x.sub(demOriginX).div(demSize), float(0.0), float(1.0)),
      clamp(xz.y.sub(demOriginZ).div(demSize), float(0.0), float(1.0)),
    );
    const lc = texture(landcoverTex, demUV);
    const conVal = lc.r;
    const decVal = lc.g;
    const cutVal = lc.a;

    const gSample = texture(assets.textures.eifelGrass, xz.mul(0.025)).rgb;
    const wildSample = texture(assets.textures.eifelWildMeadow, xz.mul(0.022)).rgb;
    const spruceSample = texture(assets.textures.eifelSpruceCanopy, xz.mul(0.011)).rgb;
    const autumnSample = texture(assets.textures.eifelAutumnCanopy, xz.mul(0.012)).rgb;
    const rUV = mix(
      positionWorld.xy,
      positionWorld.zy,
      smoothstep(float(0.45), float(0.55), abs(normalWorld.x).sub(abs(normalWorld.z))),
    ).mul(0.018);
    const rSample = texture(assets.textures.burgBasalt, rUV).rgb;

    const tone = grassTone(xz.mul(0.28));
    const cutCol = gSample.mul(vec3(0.44, 0.92, 0.36)).add(tone.mul(0.18));
    const wildCol = wildSample.mul(vec3(0.52, 0.76, 0.36));
    const meadowCol = mix(wildCol, cutCol, smoothstep(float(0.72), float(0.90), cutVal));

    // Authentic Eifel conifer vs vibrant autumn beech forest blend driven by OSM leaf_type!
    const decShare = smoothstep(float(0.15), float(0.75), decVal.div(conVal.add(decVal).max(0.05)));
    const forestCol = mix(
      spruceSample.mul(vec3(0.32, 0.62, 0.48)),
      autumnSample.mul(vec3(0.92, 0.66, 0.32)),
      decShare.mul(0.82),
    );
    const basaltCol = rSample.mul(vec3(0.38, 0.39, 0.42));

    const slopeRock = smoothstep(float(0.76), float(0.46), normalWorld.y);
    const forestMix = smoothstep(float(0.18), float(0.58), conVal.max(decVal));
    const baseTerrain = mix(meadowCol, forestCol, forestMix.mul(0.95));
    eifelMat.colorNode = mix(baseTerrain, basaltCol, slopeRock).mul(cloudShadowMask(xz));

    // 1. Core 7.6 km × 7.6 km high-resolution EU-DEM mesh
    const res = track.demRes;
    const coreGeo = new THREE.PlaneGeometry(demSize, demSize, res - 1, res - 1);
    coreGeo.rotateX(-Math.PI / 2);
    // Align plane center with DEM grid origin
    coreGeo.translate(demOriginX + demSize * 0.5, 0, demOriginZ + demSize * 0.5);

    const pos = coreGeo.attributes.position as THREE.BufferAttribute;
    for (let iz = 0; iz < res; iz++) {
      for (let ix = 0; ix < res; ix++) {
        const idx = iz * res + ix;
        const wx = pos.getX(idx);
        const wz = pos.getZ(idx);
        let y = track.dem[idx];

        // Depress DEM underneath the track corridor & bridge spans so chunk skirts NEVER poke through!
        const nearest = track.distanceToTrack(wx, wz);
        if (nearest.bridge && nearest.dist < 48) {
          const bDrop = Math.max(0, 1 - nearest.dist / 48);
          y = Math.min(y, nearest.y - 8.2 * bDrop - 1.5);
        } else if (nearest.dist < 62) {
          if (nearest.dist < 38) {
            y = Math.min(y - 2.6, nearest.y - 2.2);
          } else {
            const t = (nearest.dist - 38) / 24;
            const depressY = Math.min(y - 2.6, nearest.y - 2.2);
            y = depressY * (1 - t) + y * t;
          }
        }
        pos.setY(idx, y);
      }
    }
    coreGeo.computeVertexNormals();
    const coreMesh = new THREE.Mesh(coreGeo, eifelMat);
    coreMesh.name = 'eifel_dem_core';
    coreMesh.receiveShadow = true;
    coreMesh.castShadow = false;
    coreMesh.frustumCulled = false;
    this.group.add(coreMesh);

    // 2. Surrounding 24 km × 24 km rolling Eifel horizon hills (no snow-capped Dolomites!)
    const outerGeo = new THREE.PlaneGeometry(24000, 24000, 96, 96);
    outerGeo.rotateX(-Math.PI / 2);
    const oPos = outerGeo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < oPos.count; i++) {
      const wx = oPos.getX(i);
      const wz = oPos.getZ(i);
      const dx = Math.max(0, Math.abs(wx) - demSize * 0.46);
      const dz = Math.max(0, Math.abs(wz) - demSize * 0.46);
      const edgeD = Math.hypot(dx, dz);
      if (edgeD <= 0.1) {
        // Sink cleanly below core DEM inside the mapped 7.6km square
        oPos.setY(i, track.sampleDemHeight(wx, wz) - 22.0);
      } else {
        const baseH = track.sampleDemHeight(wx, wz);
        const ridge = fbm2D(wx * 0.00028 + 2.4, wz * 0.00028 - 5.1, 4) * 210.0;
        const blend = Math.min(1, edgeD / 1400);
        oPos.setY(i, baseH - 18.0 * (1 - blend) + ridge * blend * 0.65);
      }
    }
    outerGeo.computeVertexNormals();
    const outerMesh = new THREE.Mesh(outerGeo, eifelMat);
    outerMesh.name = 'eifel_horizon_hills';
    outerMesh.frustumCulled = false;
    this.group.add(outerMesh);

    // 3. Populate 32,000 Octahedral Forest Impostors strictly guided by RGBA landcover_map.bin!
    const rand = seededRandom(192706);
    const spruceList: ImpostorTreePlacement[] = [];
    const larchList: ImpostorTreePlacement[] = [];
    const castle = track.world.castle;

    let attempts = 0;
    const maxTotal = 32000;
    while (spruceList.length + larchList.length < maxTotal && attempts < 140000) {
      attempts++;
      const wx = demOriginX + 100 + rand() * (demSize - 200);
      const wz = demOriginZ + 100 + rand() * (demSize - 200);
      const lcSample = track.sampleLandcover(wx, wz);
      if (Math.max(lcSample.conifer, lcSample.deciduous) < 0.30) continue;

      if (Math.hypot(wx - castle.x, wz - castle.z) < 92) continue;
      const nearest = track.distanceToTrack(wx, wz);
      if (nearest.dist < 40) continue;

      const wy = track.sampleDemHeight(wx, wz);
      const decShare = lcSample.deciduous / Math.max(0.01, lcSample.conifer + lcSample.deciduous);
      const isLarch = rand() < decShare * 0.45;
      const h = 21 + rand() * 22;
      const p: ImpostorTreePlacement = {
        x: wx,
        y: wy - 1.5,
        z: wz,
        height: h,
        width: h * (isLarch ? 0.68 : 0.72) * (0.9 + rand() * 0.25),
        yaw: rand() * Math.PI * 2,
        seed: rand() * 100.0,
      };
      if (isLarch) larchList.push(p);
      else spruceList.push(p);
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
    this.group.add(spruceImp.mesh, larchImp.mesh);
    console.info(`[EifelWorld] Forest impostors placed: ${spruceList.length} spruce + ${larchList.length} larch`);
  }
}
