import * as THREE from 'three/webgpu';
import { positionWorld, texture, vec3 } from 'three/tsl';
import { NordschleifeTrack } from '../road/nordschleife';
import type { LoadedAssets } from './AssetBank';
import { createAcousticWallTexture, createBridgeBannerTexture } from './NurburgringTextures';

/**
 * Iconic pin-to-pin Nürburgring architectural landmarks:
 *  - Burg Nürburg medieval hilltop castle (Bergfried keep, curtain walls, twin slate towers)
 *  - T13 Start/Finish Gantry + Pit Wall + Grandstand
 *  - Breidscheid Overpass Bridge + Famous Graffiti Acoustic Wall + B258 road underneath
 *  - Bilstein / Antoniusbuche Bridge (Döttinger Höhe)
 *  - BMW M / Quiddelbacher Bridge
 *  - ADAC / Yokohama Bridge (Pflanzgarten)
 *  - Touristenzufahrt / Devil's Diner Entry Complex (Döttinger Höhe)
 *  - Brünnchen Spectator Terrace
 *  - Real OSM Eifel Villages (Nürburg, Breidscheid, Quiddelbach, Müllenbach)
 *  - Nürburgring GP-Strecke South Complex + Grandstands + ring°racer Tower
 */
export class NurburgLandmarks {
  public readonly group = new THREE.Group();

  constructor(track: NordschleifeTrack, assets: LoadedAssets) {
    this.group.name = 'nurburg_landmarks';

    this.buildBurgNurburg(track, assets);
    this.buildVillages(track, assets);
    this.buildGpComplex(track);
    this.buildTracksideBridgesAndGantries(track);
    this.buildBrunnchenTerrace(track);
    this.buildTouristenEntry(track);
  }

  /**
   * Medieval Burg Nürburg castle perched on its real 678 m basalt summit inside the loop.
   */
  private buildBurgNurburg(track: NordschleifeTrack, assets: LoadedAssets): void {
    const castle = track.world.castle;
    const cg = new THREE.Group();
    cg.name = 'burg_nurburg_castle';
    const baseY = track.sampleDemHeight(castle.x, castle.z);
    cg.position.set(castle.x, baseY - 2.0, castle.z);

    // Volcanic Eifel basalt / medieval castle masonry (Gemini PBR!)
    const stoneMat = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.burgBasaltNor,
      normalScale: new THREE.Vector2(1.85, 1.85),
      roughnessMap: assets.textures.burgBasaltRough,
      roughness: 0.90,
      diffuseRoughness: 0.90,
      metalness: 0.0,
    });
    stoneMat.colorNode = texture(assets.textures.burgBasalt, positionWorld.xy.add(positionWorld.zy).mul(0.085))
      .rgb.mul(vec3(0.92, 0.91, 0.89));

    const slateRoofMat = new THREE.MeshPhysicalNodeMaterial({
      map: assets.textures.eifelSlate,
      normalMap: assets.textures.eifelSlateNor,
      normalScale: new THREE.Vector2(1.5, 1.5),
      roughness: 0.66,
      metalness: 0.14,
    });
    const darkOpeningMat = new THREE.MeshStandardNodeMaterial({
      color: 0x16181c,
      roughness: 0.95,
    });

    // Basalt foundation plinth so castle walls sit cleanly on the rocky peak
    const plinth = new THREE.Mesh(new THREE.CylinderGeometry(36, 54, 14, 16), stoneMat);
    plinth.position.y = -4;
    plinth.castShadow = true;
    plinth.receiveShadow = true;
    cg.add(plinth);

    // Central cylindrical Bergfried Keep (iconic silhouette seen across the entire Nordschleife!)
    const keepGeo = new THREE.CylinderGeometry(5.1, 5.8, 28, 18);
    const keep = new THREE.Mesh(keepGeo, stoneMat);
    keep.position.set(0, 15, 0);
    keep.castShadow = true;
    keep.receiveShadow = true;
    cg.add(keep);

    // Upper stepped parapet & crenellations
    const rim = new THREE.Mesh(new THREE.CylinderGeometry(5.55, 5.2, 1.6, 18), stoneMat);
    rim.position.set(0, 29.2, 0);
    cg.add(rim);
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * Math.PI * 2;
      const merlon = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.35, 1.1), stoneMat);
      merlon.position.set(Math.cos(a) * 5.05, 30.5, Math.sin(a) * 5.05);
      merlon.rotation.y = -a;
      cg.add(merlon);
    }

    // Small dark watch slits on the Bergfried
    for (let h of [12, 18, 24]) {
      for (let i = 0; i < 4; i++) {
        const a = (i / 4) * Math.PI * 2 + h * 0.1;
        const slit = new THREE.Mesh(new THREE.BoxGeometry(0.45, 1.5, 0.4), darkOpeningMat);
        slit.position.set(Math.cos(a) * 5.35, h, Math.sin(a) * 5.35);
        slit.rotation.y = -a + Math.PI / 2;
        cg.add(slit);
      }
    }

    // Flanking inner round towers with classic conical Eifel slate roofs (matching ref_burg2.png)
    const addSlateTower = (tx: number, tz: number, r: number, h: number) => {
      const tMesh = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.94, r, h, 14), stoneMat);
      tMesh.position.set(tx, h * 0.5 + 1.5, tz);
      tMesh.castShadow = true;
      tMesh.receiveShadow = true;
      const roof = new THREE.Mesh(new THREE.ConeGeometry(r * 1.18, r * 2.1, 14), slateRoofMat);
      roof.position.set(tx, h + 1.5 + r * 1.0, tz);
      roof.castShadow = true;
      cg.add(tMesh, roof);
    };
    addSlateTower(-14, 10, 3.8, 16);
    addSlateTower(16, -9, 3.4, 14);
    addSlateTower(-18, -14, 3.2, 12);

    // Ruined Palas / Inner residential keep walls
    const palas = new THREE.Mesh(new THREE.BoxGeometry(16, 11.5, 9), stoneMat);
    palas.position.set(10, 7.0, 9);
    palas.rotation.y = 0.42;
    palas.castShadow = true;
    palas.receiveShadow = true;
    cg.add(palas);

    // Outer polygonal curtain wall following actual OSM castle polygon (way 31010481)
    const poly = castle.polygon;
    if (poly && poly.length >= 3) {
      for (let i = 0; i < poly.length; i++) {
        const [x0, z0] = poly[i];
        const [x1, z1] = poly[(i + 1) % poly.length];
        const lx0 = x0 - castle.x;
        const lz0 = z0 - castle.z;
        const lx1 = x1 - castle.x;
        const lz1 = z1 - castle.z;
        const segLen = Math.hypot(lx1 - lx0, lz1 - lz0);
        if (segLen < 1.5 || segLen > 120) continue;
        const wallH = 7.5 + (i % 3) * 1.4;
        const wall = new THREE.Mesh(new THREE.BoxGeometry(segLen + 0.8, wallH, 1.9), stoneMat);
        wall.position.set((lx0 + lx1) * 0.5, wallH * 0.5 - 1.5, (lz0 + lz1) * 0.5);
        wall.rotation.y = -Math.atan2(lz1 - lz0, lx1 - lx0);
        wall.castShadow = true;
        wall.receiveShadow = true;
        cg.add(wall);
      }
    } else {
      // Clean fallback ring wall
      const ringWall = new THREE.Mesh(new THREE.CylinderGeometry(28, 30, 8.5, 12, 1, true), stoneMat);
      ringWall.position.y = 4;
      cg.add(ringWall);
    }

    this.group.add(cg);
  }

  /**
   * Instanced German Eifel village buildings (plaster walls + dark slate gabled roofs)
   * grounded cleanly onto EU-DEM coordinates across Nürburg, Breidscheid, Quiddelbach & Müllenbach.
   */
  private buildVillages(track: NordschleifeTrack, assets: LoadedAssets): void {
    const bldgs = track.world.buildings;
    if (!bldgs.length) return;

    const wallGeo = new THREE.BoxGeometry(1, 1, 1);
    wallGeo.translate(0, 0.5, 0);
    const roofGeo = new THREE.ConeGeometry(0.76, 1, 4);
    roofGeo.rotateY(Math.PI / 4);
    roofGeo.translate(0, 0.5, 0);

    const wallMat = new THREE.MeshPhysicalNodeMaterial({
      map: assets.textures.eifelHouse,
      normalMap: assets.textures.eifelHouseNor,
      normalScale: new THREE.Vector2(1.25, 1.25),
      roughness: 0.86,
      metalness: 0.0,
    });
    const roofMat = new THREE.MeshPhysicalNodeMaterial({
      map: assets.textures.eifelSlate,
      normalMap: assets.textures.eifelSlateNor,
      normalScale: new THREE.Vector2(1.4, 1.4),
      roughness: 0.68,
      metalness: 0.12,
    });

    const wallInst = new THREE.InstancedMesh(wallGeo, wallMat, bldgs.length);
    const roofInst = new THREE.InstancedMesh(roofGeo, roofMat, bldgs.length);
    wallInst.name = 'eifel_village_walls';
    roofInst.name = 'eifel_village_roofs';
    wallInst.receiveShadow = true;
    roofInst.castShadow = true;

    const dummy = new THREE.Object3D();
    const col = new THREE.Color();

    for (let i = 0; i < bldgs.length; i++) {
      const b = bldgs[i];
      const yGround = track.sampleDemHeight(b.x, b.z) - 0.6;

      dummy.position.set(b.x, yGround, b.z);
      dummy.rotation.set(0, b.yaw, 0);
      dummy.scale.set(b.w, b.h, b.d);
      dummy.updateMatrix();
      wallInst.setMatrixAt(i, dummy.matrix);

      col.set(b.color && b.color.startsWith('#') ? b.color : '#e2dac4');
      wallInst.setColorAt(i, col);

      const roofH = Math.min(6.5, Math.max(2.4, Math.min(b.w, b.d) * 0.42));
      dummy.position.set(b.x, yGround + b.h - 0.1, b.z);
      dummy.scale.set(b.w * 1.04, roofH, b.d * 1.04);
      dummy.updateMatrix();
      roofInst.setMatrixAt(i, dummy.matrix);

      col.set(b.roof && b.roof.startsWith('#') ? b.roof : '#2c3136');
      roofInst.setColorAt(i, col);
    }

    wallInst.instanceMatrix.needsUpdate = true;
    roofInst.instanceMatrix.needsUpdate = true;
    if (wallInst.instanceColor) wallInst.instanceColor.needsUpdate = true;
    if (roofInst.instanceColor) roofInst.instanceColor.needsUpdate = true;
    wallInst.frustumCulled = false;
    roofInst.frustumCulled = false;
    this.group.add(wallInst, roofInst);
  }

  /**
   * South Nürburgring GP-Strecke skyline visible from T13 & Döttinger Höhe:
   * asphalt ribbon, tiered grandstands, pit building, and iconic red/silver tower silhouette.
   */
  private buildGpComplex(track: NordschleifeTrack): void {
    const gpMat = new THREE.MeshStandardNodeMaterial({ color: 0x2a2c30, roughness: 0.85 });
    for (const poly of track.world.gpTrack) {
      if (poly.pts.length < 2) continue;
      const verts: number[] = [];
      const indices: number[] = [];
      const hw = 6.5;
      for (let i = 0; i < poly.pts.length; i++) {
        const [x, y, z] = poly.pts[i];
        const next = poly.pts[Math.min(poly.pts.length - 1, i + 1)];
        const prev = poly.pts[Math.max(0, i - 1)];
        const dx = next[0] - prev[0];
        const dz = next[2] - prev[2];
        const l = Math.hypot(dx, dz) || 1;
        const rx = -dz / l;
        const rz = dx / l;
        const gY = Math.max(y, track.sampleDemHeight(x, z)) + 0.35;
        verts.push(x - rx * hw, gY, z - rz * hw, x + rx * hw, gY, z + rz * hw);
        if (i < poly.pts.length - 1) {
          const c = i * 2;
          indices.push(c, c + 1, c + 2, c + 1, c + 3, c + 2);
        }
      }
      const g = new THREE.BufferGeometry();
      const uvs = new Float32Array((verts.length / 3) * 2);
      for (let i = 0; i < verts.length / 3; i++) {
        uvs[i * 2] = verts[i * 3] * 0.05;
        uvs[i * 2 + 1] = verts[i * 3 + 2] * 0.05;
      }
      g.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
      g.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      g.setIndex(indices);
      g.computeVertexNormals();
      this.group.add(new THREE.Mesh(g, gpMat));
    }

    // Grandstands (from OSM)
    const gsBodyMat = new THREE.MeshStandardNodeMaterial({ color: 0xcbd0d4, roughness: 0.72, metalness: 0.15 });
    const gsRoofMat = new THREE.MeshStandardNodeMaterial({ color: 0xaa2024, roughness: 0.55, metalness: 0.25 });
    for (const gs of track.world.grandstands.slice(0, 14)) {
      const y = track.sampleDemHeight(gs.x, gs.z);
      const grp = new THREE.Group();
      grp.position.set(gs.x, y - 0.5, gs.z);
      grp.rotation.y = gs.yaw;
      const body = new THREE.Mesh(new THREE.BoxGeometry(gs.w, 12, gs.d), gsBodyMat);
      body.position.y = 6;
      const roof = new THREE.Mesh(new THREE.BoxGeometry(gs.w * 1.06, 1.4, gs.d * 1.12), gsRoofMat);
      roof.position.y = 13.5;
      grp.add(body, roof);
      this.group.add(grp);
    }

    // Iconic red/silver Nürburgring Boulevard / Hotel Tower silhouette near T13
    const t13 = track.sampleRoad(0);
    const towerX = t13.pos.x + t13.right.x * 165;
    const towerZ = t13.pos.z + t13.right.z * 165;
    const towerY = track.sampleDemHeight(towerX, towerZ);
    const towerGrp = new THREE.Group();
    towerGrp.position.set(towerX, towerY, towerZ);
    const hotel = new THREE.Mesh(new THREE.BoxGeometry(58, 22, 16), new THREE.MeshStandardNodeMaterial({ color: 0x3b4046, roughness: 0.4, metalness: 0.5 }));
    hotel.position.y = 11;
    const spire = new THREE.Mesh(new THREE.BoxGeometry(6, 46, 6), gsRoofMat);
    spire.position.set(-22, 23, 0);
    towerGrp.add(hotel, spire);
    this.group.add(towerGrp);
  }

  private placeOverheadBridge(
    track: NordschleifeTrack,
    s: number,
    title: string,
    subtitle: string,
    bgHex: string,
    fgHex: string,
    accentHex: string,
    clearanceH = 6.2,
  ): THREE.Group {
    const sample = track.sampleRoad(s);
    const spanW = sample.halfWidth * 2 + 8.5;
    const g = new THREE.Group();
    g.position.set(sample.pos.x, sample.pos.y, sample.pos.z);
    g.rotation.y = Math.atan2(-sample.tangent.x, -sample.tangent.z);

    const steelMat = new THREE.MeshStandardNodeMaterial({ color: 0x4b5158, roughness: 0.48, metalness: 0.72 });
    const bannerTex = createBridgeBannerTexture(title, subtitle, bgHex, fgHex, accentHex);
    const bannerMat = new THREE.MeshStandardNodeMaterial({
      map: bannerTex,
      roughness: 0.42,
      metalness: 0.12,
      side: THREE.DoubleSide,
    });

    const deck = new THREE.Mesh(new THREE.BoxGeometry(spanW, 2.1, 3.2), steelMat);
    deck.position.y = clearanceH + 1.05;
    deck.castShadow = true;
    deck.receiveShadow = true;

    const frontSign = new THREE.Mesh(new THREE.PlaneGeometry(spanW * 0.94, 2.05), bannerMat);
    frontSign.position.set(0, clearanceH + 1.05, 1.63);
    const backSign = new THREE.Mesh(new THREE.PlaneGeometry(spanW * 0.94, 2.05), bannerMat);
    backSign.position.set(0, clearanceH + 1.05, -1.63);
    backSign.rotation.y = Math.PI;

    const pillarGeo = new THREE.BoxGeometry(1.1, clearanceH + 2.8, 2.2);
    const pL = new THREE.Mesh(pillarGeo, steelMat);
    pL.position.set(-spanW * 0.48, (clearanceH + 1.4) * 0.5 - 0.6, 0);
    const pR = new THREE.Mesh(pillarGeo, steelMat);
    pR.position.set(spanW * 0.48, (clearanceH + 1.4) * 0.5 - 0.6, 0);
    pL.castShadow = true;
    pR.castShadow = true;

    g.add(deck, frontSign, backSign, pL, pR);
    this.group.add(g);
    return g;
  }

  private buildTracksideBridgesAndGantries(track: NordschleifeTrack): void {
    // 1. T13 Start / Finish Timing Gantry + Covered Grandstand
    const t13Gantry = this.placeOverheadBridge(
      track,
      10,
      'NÜRBURGRING',
      'NORDSCHLEIFE  ·  T13 START / FINISH',
      '#15181c',
      '#f2f0e8',
      '#c8282b',
      6.4,
    );
    // Glowing red/green start light pods
    const podMat = new THREE.MeshStandardNodeMaterial({ color: 0x111111, roughness: 0.35 });
    const lightGreen = new THREE.MeshStandardNodeMaterial({ color: 0x35e062 });
    lightGreen.emissiveNode = vec3(0.18, 1.4, 0.35);
    for (const lx of [-2.4, -0.8, 0.8, 2.4]) {
      const pod = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.75, 0.35), podMat);
      pod.position.set(lx, 6.2, 1.65);
      const lamp = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.1, 10), lightGreen);
      lamp.rotation.x = Math.PI / 2;
      lamp.position.set(lx, 6.2, 1.84);
      t13Gantry.add(pod, lamp);
    }

    // T13 Grandstand offset cleanly outside track verge (>= 34 m from centerline)
    const t13 = track.sampleRoad(52);
    const gsG = new THREE.Group();
    gsG.position.set(t13.pos.x + t13.right.x * 34.0, t13.pos.y - 0.5, t13.pos.z + t13.right.z * 34.0);
    gsG.rotation.y = Math.atan2(-t13.tangent.x, -t13.tangent.z);
    const tierMat = new THREE.MeshStandardNodeMaterial({ color: 0xc8c6be, roughness: 0.85 });
    const roofMat = new THREE.MeshStandardNodeMaterial({ color: 0xb02226, roughness: 0.55 });
    const tiers = new THREE.Mesh(new THREE.BoxGeometry(11, 8.5, 68), tierMat);
    tiers.position.y = 4.25;
    tiers.castShadow = true;
    const roof = new THREE.Mesh(new THREE.BoxGeometry(14, 0.9, 72), roofMat);
    roof.position.set(-1.0, 10.5, 0);
    gsG.add(tiers, roof);
    this.group.add(gsG);

    // 2. BMW M Bridge near Quiddelbacher / Hatzenbach
    const qSec = track.findSectionByName('Quiddelbacher') || track.findSectionByName('Hatzenbach');
    if (qSec) {
      this.placeOverheadBridge(track, qSec.sMid, 'BMW M', 'POWERED BY M  ·  NORDSCHLEIFE', '#141c2e', '#f4f6fa', '#2684d4', 6.0);
    }

    // 3. Breidscheid Overpass Bridge + Famous Graffiti Acoustic Barrier Wall (matching BreidscheidBridge.jpg!)
    const brSec = track.findSectionByName('Breidscheid');
    if (brSec) {
      const sBr = brSec.sMid;
      const sample = track.sampleRoad(sBr);
      const acousticTex = createAcousticWallTexture();
      const acousticMat = new THREE.MeshStandardNodeMaterial({
        map: acousticTex,
        roughness: 0.62,
        metalness: 0.45,
        side: THREE.DoubleSide,
      });

      const brGroup = new THREE.Group();
      brGroup.name = 'breidscheid_acoustic_wall';
      // Curve corrugated graffiti acoustic wall along driver's left outside edge
      const segs = 12;
      const wallSpan = 72;
      for (let i = 0; i < segs; i++) {
        const si = sBr - wallSpan * 0.5 + (i / segs) * wallSpan;
        const p = track.sampleRoad(si);
        const side = -1;
        const lat = side * (p.halfWidth + 2.35);
        const wx = p.pos.x + p.right.x * lat;
        const wz = p.pos.z + p.right.z * lat;
        const panel = new THREE.Mesh(new THREE.BoxGeometry(0.28, 3.85, wallSpan / segs + 0.5), acousticMat);
        panel.position.set(wx, p.pos.y + 1.95, wz);
        panel.rotation.y = Math.atan2(-p.tangent.x, -p.tangent.z);
        panel.castShadow = true;
        panel.receiveShadow = true;
        brGroup.add(panel);
      }

      // Crossing B258 asphalt road running UNDER Breidscheid bridge!
      const b258Mat = new THREE.MeshStandardNodeMaterial({ color: 0x35373a, roughness: 0.88 });
      const b258 = new THREE.Mesh(new THREE.PlaneGeometry(11, 88), b258Mat);
      b258.rotation.x = -Math.PI / 2;
      b258.rotation.z = Math.atan2(sample.tangent.x, sample.tangent.z) + Math.PI / 2;
      b258.position.set(sample.pos.x, sample.pos.y - 5.6, sample.pos.z);
      brGroup.add(b258);

      // Bridge banner slightly ahead at Ex-Mühle exit
      this.placeOverheadBridge(track, sBr + 65, 'BREIDSCHEID', '320 m ASL  ·  ADENAU', '#26323e', '#f2f0e6', '#e0b83a', 6.2);
      this.group.add(brGroup);
    }

    // 4. ADAC / Yokohama Bridge near Pflanzgarten / Brünnchen
    const pfSec = track.findSectionByName('Pflanzgarten');
    if (pfSec) {
      this.placeOverheadBridge(track, pfSec.sMid, 'YOKOHAMA', 'NÜRBURGRING  ·  PFLANZGARTEN', '#b81d24', '#ffffff', '#14161a', 6.2);
    }

    // 5. Iconic BILSTEIN / Antoniusbuche Bridge spanning the Döttinger Höhe 12m straight!
    const dhSec = track.findSectionByName('Antoniusbuche') || track.findSectionByName('Döttinger Höhe');
    if (dhSec) {
      this.placeOverheadBridge(track, dhSec.sMid, 'BILSTEIN', 'DÖTTINGER HÖHE  ·  ANTONIUSBUCHE', '#f0c028', '#153a7a', '#153a7a', 6.5);
    }
  }

  /** Brünnchen ("YouTube Corner") spectator viewing hillside, apron & tents. */
  private buildBrunnchenTerrace(track: NordschleifeTrack): void {
    const brSec = track.findSectionByName('Brünnchen');
    if (!brSec) return;
    const sample = track.sampleRoad(brSec.sMid);
    const grp = new THREE.Group();
    grp.name = 'brunnchen_spectator_area';

    const tentColors = [0xd83b2e, 0x2a6fb8, 0xe8e4dc, 0xe2a82e, 0x3b8c52];
    const tentGeo = new THREE.BoxGeometry(3.2, 2.3, 3.2);
    tentGeo.translate(0, 1.15, 0);
    for (let i = 0; i < 10; i++) {
      const si = brSec.sMid - 65 + i * 14;
      const p = track.sampleRoad(si);
      const lat = -(p.halfWidth + 13.5 + (i % 3) * 4.5);
      const wx = p.pos.x + p.right.x * lat;
      const wz = p.pos.z + p.right.z * lat;
      const wy = track.terrainHeightAtRoad(si, lat, wx, wz);
      const tent = new THREE.Mesh(
        tentGeo,
        new THREE.MeshStandardNodeMaterial({ color: tentColors[i % tentColors.length], roughness: 0.78 }),
      );
      tent.position.set(wx, wy - 0.15, wz);
      tent.rotation.y = i * 0.4;
      tent.castShadow = true;
      grp.add(tent);
    }

    // Wooden viewing terrace railing overlooking double-apex Brünnchen
    const rail = new THREE.Mesh(
      new THREE.BoxGeometry(0.25, 1.2, 54),
      new THREE.MeshStandardNodeMaterial({ color: 0x6a5038, roughness: 0.9 }),
    );
    const rl = -(sample.halfWidth + 8.5);
    const rx = sample.pos.x + sample.right.x * rl;
    const rz = sample.pos.z + sample.right.z * rl;
    const ry = track.terrainHeightAtRoad(brSec.sMid, rl, rx, rz);
    rail.position.set(rx, ry + 0.6, rz);
    rail.rotation.y = Math.atan2(-sample.tangent.x, -sample.tangent.z);
    grp.add(rail);
    this.group.add(grp);
  }

  /** Touristenzufahrt & Devil's Diner Entry Complex off Döttinger Höhe. */
  private buildTouristenEntry(track: NordschleifeTrack): void {
    const dh = track.findSectionByName('Döttinger Höhe');
    if (!dh) return;
    const p = track.sampleRoad(dh.sEnd - 120);
    const lat = p.halfWidth + 24;
    const wx = p.pos.x + p.right.x * lat;
    const wz = p.pos.z + p.right.z * lat;
    const wy = track.terrainHeightAtRoad(dh.sEnd - 120, lat, wx, wz);

    const grp = new THREE.Group();
    grp.position.set(wx, wy - 0.2, wz);
    grp.rotation.y = Math.atan2(-p.tangent.x, -p.tangent.z);

    // Devil's Diner timber & glass building
    const diner = new THREE.Mesh(
      new THREE.BoxGeometry(16, 5.2, 26),
      new THREE.MeshStandardNodeMaterial({ color: 0x6e472b, roughness: 0.82 }),
    );
    diner.position.y = 2.6;
    const roof = new THREE.Mesh(
      new THREE.BoxGeometry(18, 0.8, 28),
      new THREE.MeshStandardNodeMaterial({ color: 0x26292e, roughness: 0.65 }),
    );
    roof.position.y = 5.4;
    // Toll arch canopy
    const toll = new THREE.Mesh(
      new THREE.BoxGeometry(14, 0.9, 10),
      new THREE.MeshStandardNodeMaterial({ color: 0xc8282b, roughness: 0.45 }),
    );
    toll.position.set(-14, 4.6, 0);
    grp.add(diner, roof, toll);
    this.group.add(grp);
  }
}
