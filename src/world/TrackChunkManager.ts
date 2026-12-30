import * as THREE from 'three/webgpu';
import {
  abs,
  atan,
  attribute,
  cameraPosition,
  clamp,
  cos,
  dot,
  float,
  max,
  mix,
  normalWorld,
  normalize,
  positionWorld,
  pow,
  reflect,
  screenUV,
  sin,
  smoothstep,
  texture,
  uv,
  vec2,
  vec3,
} from 'three/tsl';
import {
  NordschleifeTrack,
  seededRandom,
  type TrackSample,
} from '../road/nordschleife';
import type { LoadedAssets, PropAsset } from './AssetBank';
import type { ProcTreeBank } from './ProcTreeBank';
import type { DynamicTrackSurface } from './DynamicTrackSurface';
import {
  createKmSignTexture,
  createSectionBoardTexture,
} from './NurburgringTextures';
import {
  cloudShadowMask,
  roadWetness,
  trackDynOriginUniform,
  trackDynSizeUniform,
  windTime,
} from './tslShared';

const CHUNK_LEN = 80;
const ROAD_SEGS = 28;
const VERGE_SEGS = 16;
const CHUNKS_BEHIND = 2;
const CHUNKS_AHEAD = 7;
const MAX_SPATIAL_CHUNKS = 5;
const SPATIAL_RADIUS = 540;

// 13 lateral normalized stations (-1.08 .. +1.08) — dense on inside (-1..+0.08) for crisp Karussell bowl!
const LATERAL_NORMS = [
  -1.08, -1.0, -0.82, -0.62, -0.42, -0.22, -0.04, 0.08, 0.28, 0.54, 0.80, 1.0, 1.08,
];

// Roadside verge skirt lateral offsets beyond road edge (in meters) — extends cleanly over depressed DEM
const VERGE_DISTS = [0.04, 1.1, 2.5, 4.8, 8.5, 15.0, 26.0, 42.0, 64.0];

interface ChunkMeta {
  index: number;
  sStart: number;
  sEnd: number;
  cx: number;
  cy: number;
  cz: number;
}

interface ChunkRecord {
  index: number;
  group: THREE.Group;
  nearGroup: THREE.Group;
  farGroup: THREE.Group;
  geometries: THREE.BufferGeometry[];
  materials: THREE.Material[];
  shadowCasters: THREE.InstancedMesh[];
}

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

export class TrackChunkManager {
  private readonly scene: THREE.Scene;
  private readonly track: NordschleifeTrack;
  private readonly assets: LoadedAssets;
  private readonly procTrees: ProcTreeBank;
  private readonly chunkCount: number;
  private readonly chunkMetas: ChunkMeta[] = [];
  private readonly chunks = new Map<number, ChunkRecord>();

  private readonly roadMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly kerbMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly armcoMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly armcoPostMaterial: THREE.MeshStandardNodeMaterial;
  private readonly catchFenceMaterial: THREE.MeshStandardNodeMaterial;
  private readonly catchPostMaterial: THREE.MeshStandardNodeMaterial;
  private readonly vergeMaterial: THREE.MeshPhysicalNodeMaterial;
  private readonly bridgeConcreteMaterial: THREE.MeshStandardNodeMaterial;
  private readonly tireMaterial: THREE.MeshStandardNodeMaterial;
  private readonly marshalWallMat: THREE.MeshStandardNodeMaterial;
  private readonly marshalWindowMat: THREE.MeshStandardNodeMaterial;
  private readonly marshalOrangeMat: THREE.MeshStandardNodeMaterial;

  private readonly armcoPostGeo: THREE.BoxGeometry;
  private readonly catchPostGeo: THREE.CylinderGeometry;
  private readonly reflectorTabGeo: THREE.BoxGeometry;
  private readonly reflectorWhiteMat: THREE.MeshPhysicalNodeMaterial;
  private readonly reflectorAmberMat: THREE.MeshPhysicalNodeMaterial;
  private readonly tireAsset: PropAsset;
  private readonly marshalAsset: PropAsset;
  private readonly kmTextures = new Map<number, THREE.CanvasTexture>();
  private readonly sectionTextures = new Map<string, THREE.CanvasTexture>();
  private readonly signPostGeo: THREE.CylinderGeometry;
  private readonly kmBoardGeo: THREE.BoxGeometry;
  private readonly secBoardGeo: THREE.BoxGeometry;
  private readonly signPostMat: THREE.MeshStandardNodeMaterial;

  private lastCenterChunk = Number.NaN;
  private lastCamX = Number.NaN;
  private lastCamZ = Number.NaN;

  constructor(
    scene: THREE.Scene,
    track: NordschleifeTrack,
    assets: LoadedAssets,
    procTrees: ProcTreeBank,
    dynamicSurface: DynamicTrackSurface,
    roadReflectorNode: THREE.Node<'vec4'> | null = null,
  ) {
    this.scene = scene;
    this.track = track;
    this.assets = assets;
    this.procTrees = procTrees;

    this.chunkCount = Math.ceil(track.totalLength / CHUNK_LEN);
    const actualChunkLen = track.totalLength / this.chunkCount;
    for (let i = 0; i < this.chunkCount; i++) {
      const sStart = i * actualChunkLen;
      const sEnd = (i + 1) * actualChunkLen;
      const mid = track.sampleRoad((sStart + sEnd) * 0.5);
      this.chunkMetas.push({
        index: i,
        sStart,
        sEnd,
        cx: mid.pos.x,
        cy: mid.pos.y,
        cz: mid.pos.z,
      });
    }

    const graffitiTex = assets.textures.nringGraffitiAlpha;
    const armcoTex = assets.textures.nringArmco;
    const catchFenceTex = assets.textures.nringFenceAlpha;

    // --- 1. Mirror-Like Wet Nordschleife Asphalt + Snell Puddle Refraction + Fresnel Sky Reflection ---
    this.roadMaterial = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.eifelAsphaltNor,
      normalScale: new THREE.Vector2(1.15, 1.15),
      roughnessMap: assets.textures.eifelAsphaltRough,
      roughness: 0.42,
      metalness: 0.08,
      ior: 1.333,
      clearcoat: 0.82,
      clearcoatRoughness: 0.14,
      envMapIntensity: 1.65,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });

    const rUV = uv();
    const aKarussell = attribute('aKarussell', 'float');
    const aGraffiti = attribute('aGraffiti', 'float');
    const aLatNorm = attribute('aLatNorm', 'float');
    const aSNorm = attribute('aSNorm', 'float');

    const absLat = abs(aLatNorm);
    // Feature #8: Spline-locked Dynamic Track Evolution (live drying racing line + rubber skid marks!)
    const evoUV = vec2(aSNorm, aLatNorm.mul(0.5).add(0.5));
    const evoSample = texture(dynamicSurface.evolutionTexture, evoUV);
    const dryGroove = evoSample.r;
    const skidRubber = evoSample.g;

    // Dark rubbered-in racing line & subtle macro weathering
    const trackL = float(1.0).sub(smoothstep(float(0.10), float(0.28), abs(aLatNorm.add(0.46))));
    const trackR = float(1.0).sub(smoothstep(float(0.10), float(0.28), abs(aLatNorm.sub(0.46))));
    const trackMask = trackL.add(trackR).clamp(0.0, 1.0);
    const roadMacro = sin(positionWorld.z.mul(0.025).add(positionWorld.x.mul(0.019))).mul(0.5).add(0.5);
    const wearShade = mix(float(0.84), float(1.02), roadMacro)
      .mul(mix(float(1.0), float(0.70), trackMask))
      .mul(mix(float(1.0), float(0.42), skidRubber.clamp(0.0, 0.92)));

    // Crisp solid white track edge lines on both sides
    const whiteLineMask = smoothstep(float(0.90), float(0.925), absLat).mul(
      float(1.0).sub(smoothstep(float(0.965), float(0.99), absLat)),
    );

    // Rich organic rainwater puddles + damp sheen film across tire tracks & shoulders (parted by drying line!)
    const pNoiseA = sin(positionWorld.x.mul(0.22).add(positionWorld.z.mul(0.18)))
      .mul(cos(positionWorld.z.mul(0.14).sub(positionWorld.x.mul(0.20))))
      .mul(0.5)
      .add(0.5);
    const pNoiseB = sin(positionWorld.x.mul(0.88).sub(positionWorld.z.mul(0.64))).mul(0.5).add(0.5);
    const puddleRaw = smoothstep(float(0.32), float(0.66), pNoiseA.mul(0.65).add(pNoiseB.mul(0.35)));
    const dryAtten = float(1.0).sub(dryGroove.mul(0.78));
    const puddleMask = clamp(
      puddleRaw.mul(trackMask.max(float(0.42))).mul(roadWetness.mul(1.25)).mul(dryAtten),
      float(0.0),
      float(1.0),
    );
    const wetFilm = clamp(roadWetness.mul(0.72).mul(dryAtten.max(float(0.38))).max(puddleMask), float(0.0), float(1.0));

    // Feature #6: Interactive Wave-Equation Puddle Ripple Heightfield around BMW M4 tires & raindrops!
    const dynUV = positionWorld.xz.sub(trackDynOriginUniform).div(trackDynSizeUniform).add(0.5);
    const dynInBounds = smoothstep(float(0.02), float(0.14), dynUV.x)
      .mul(float(1.0).sub(smoothstep(float(0.86), float(0.98), dynUV.x)))
      .mul(smoothstep(float(0.02), float(0.14), dynUV.y))
      .mul(float(1.0).sub(smoothstep(float(0.86), float(0.98), dynUV.y)));
    const ripSample = texture(dynamicSurface.rippleTexture, clamp(dynUV, vec2(0.01), vec2(0.99)));
    const dynSlopeX = ripSample.g.sub(0.5).mul(2.0).mul(dynInBounds).mul(0.38);
    const dynSlopeZ = ripSample.b.sub(0.5).mul(2.0).mul(dynInBounds).mul(0.38);
    const dynFoam = ripSample.a.mul(dynInBounds).mul(puddleMask.max(wetFilm.mul(0.55)));

    // Animated rainwater micro-ripples + interactive wave-equation tire/raindrop rings!
    const ripX = sin(positionWorld.x.mul(6.8).add(windTime.mul(2.8)))
      .add(cos(positionWorld.z.mul(11.3).sub(windTime.mul(3.4))).mul(0.45))
      .mul(0.012)
      .add(dynSlopeX);
    const ripZ = cos(positionWorld.z.mul(6.2).sub(windTime.mul(2.4)))
      .add(sin(positionWorld.x.mul(10.1).add(windTime.mul(3.1))).mul(0.45))
      .mul(0.012)
      .add(dynSlopeZ);
    const waterNormal = normalize(vec3(ripX, float(1.0), ripZ));
    const finalNormal = normalize(mix(normalWorld, waterNormal, puddleMask.mul(0.90).max(dynInBounds.mul(wetFilm.mul(0.7)))));

    // Snell water-film refraction offset when sampling submerged asphalt & chalk graffiti!
    const refractOffset = vec2(ripX, ripZ).mul(puddleMask.mul(1.65).add(dynInBounds.mul(0.35)));
    const baseRoadUV = rUV.mul(vec2(1.6, 1.8));
    const roadSample = texture(assets.textures.eifelAsphalt, baseRoadUV.add(refractOffset)).rgb;
    const roadRoughSample = texture(assets.textures.eifelAsphaltRough, baseRoadUV).g;

    // Subtle authentic fan chalk/paint graffiti decal overlay (refracted underwater too!)
    const grafUV = vec2(aLatNorm.mul(0.5).add(0.5), rUV.y.mul(0.55)).add(refractOffset.mul(0.6));
    const grafTex = texture(graffitiTex, grafUV);
    const grafMask = grafTex.a.mul(aGraffiti).mul(0.36).clamp(0.0, 0.38);

    // Karussell & Mini-Karussell real-textured ribbed concrete bowl slabs on inner half (aLatNorm < 0.08)
    const innerBowlMask = smoothstep(float(0.0), float(0.18), aKarussell).mul(
      float(1.0).sub(smoothstep(float(-0.04), float(0.09), aLatNorm)),
    );
    const karUV = vec2(aLatNorm.mul(0.5).add(0.5).mul(2.0), rUV.y.mul(1.8)).add(refractOffset.mul(0.5));
    const concreteColor = texture(assets.textures.nringKarussell, karUV).rgb.mul(vec3(0.82, 0.81, 0.79));

    const cloudShade = cloudShadowMask(positionWorld.xz);

    let rCol = roadSample.mul(wearShade);
    const outerShoulder = smoothstep(float(0.99), float(1.06), absLat);
    rCol = mix(rCol, vec3(0.20, 0.18, 0.15), outerShoulder.mul(0.72));
    rCol = mix(rCol, concreteColor, innerBowlMask);
    rCol = mix(rCol, vec3(0.82, 0.81, 0.78), whiteLineMask.mul(mix(float(0.90), float(0.25), innerBowlMask)));
    rCol = mix(rCol, grafTex.rgb.mul(0.76), grafMask);
    // Subtle frothy splash foam ring trailing BMW M4 tires through standing water
    rCol = mix(rCol, vec3(0.76, 0.80, 0.85), clamp(dynFoam.mul(0.45), float(0.0), float(0.42)));

    // Beer-Lambert wet-stone absorption: darkens wet tarmac dramatically so reflections gleam!
    rCol = rCol.mul(mix(float(1.0), float(0.60), wetFilm));
    rCol = rCol.mul(mix(float(1.0), float(0.42), puddleMask));

    // Physical Schlick Fresnel + direct mirror sampling of the brooding overcast storm sky dome!
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndotv = max(dot(finalNormal, viewDir), float(0.0));
    const fresnel = float(0.04).add(float(0.96).mul(pow(float(1.0).sub(ndotv), float(3.8))));
    const reflDir = reflect(viewDir.negate(), finalNormal);
    const skyReflU = atan(reflDir.z, reflDir.x).div(Math.PI * 2).add(0.5);
    const skyReflV = clamp(float(1.0).sub(reflDir.y.max(0.0).pow(0.75)), float(0.02), float(0.98));
    const mirroredSky = pow(
      texture(assets.textures.eifelSky, vec2(skyReflU, skyReflV)).rgb,
      vec3(1.12),
    ).mul(vec3(0.92, 0.98, 1.06));
    const mirrorStrength = clamp(
      fresnel.mul(mix(float(0.28), float(0.96), wetFilm.max(puddleMask))),
      float(0.0),
      float(0.86),
    );
    const reflMix = mirrorStrength.mul(mix(float(1.0), float(0.35), innerBowlMask));

    // Feature #3: True Planar Mirror Reflector blended into wet tarmac & puddles with ripple distortion!
    const baseReflColor = roadReflectorNode
      ? mix(mirroredSky, roadReflectorNode.rgb, float(0.72))
      : mirroredSky;

    this.roadMaterial.colorNode = mix(rCol.mul(cloudShade), baseReflColor, reflMix.mul(0.62));
    const baseRough = mix(roadRoughSample.mul(0.78), float(0.26), trackMask.mul(0.80));
    const skidRough = mix(baseRough, float(0.18), skidRubber.clamp(0.0, 0.85));
    const surfRough = mix(skidRough, float(0.58), innerBowlMask);
    this.roadMaterial.roughnessNode = mix(surfRough, float(0.025), puddleMask);
    this.roadMaterial.diffuseRoughnessNode = mix(float(0.72), float(0.03), puddleMask);
    this.roadMaterial.clearcoatNode = clamp(wetFilm.mul(0.75).max(puddleMask), float(0.0), float(1.0));
    this.roadMaterial.clearcoatRoughnessNode = mix(float(0.28), float(0.02), puddleMask);
    // Feature #10: Glass-bead micro-prism retroreflection on white track edge lines!
    this.roadMaterial.retroreflectivityNode = whiteLineMask.mul(mix(float(0.95), float(0.2), innerBowlMask));
    this.roadMaterial.emissiveNode = baseReflColor.mul(reflMix).mul(0.18).add(
      screenUV.x.mul(0.0),
    );
    this.roadMaterial.normalNode = finalNormal;

    // --- 2. 3D Beveled Red-and-White Nürburgring Kerbs (Wet glossy specular!) ---
    this.kerbMaterial = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.nringKerbNor,
      normalScale: new THREE.Vector2(1.25, 1.25),
      roughness: 0.44,
      clearcoat: 0.48,
      clearcoatRoughness: 0.24,
      metalness: 0.0,
      envMapIntensity: 1.25,
    });
    const kerbCol = texture(assets.textures.nringKerb, vec2(uv().x, uv().y.mul(0.28))).rgb;
    this.kerbMaterial.colorNode = kerbCol.mul(cloudShade).mul(0.92);

    // --- 3. Wet Metallic Triple-Stack Galvanized Armco Guardrail ---
    this.armcoMaterial = new THREE.MeshPhysicalNodeMaterial({
      map: armcoTex,
      normalMap: assets.textures.nringArmcoNor,
      normalScale: new THREE.Vector2(1.4, 1.4),
      roughnessMap: assets.textures.nringArmcoRough,
      roughness: 0.24,
      metalness: 0.88,
      clearcoat: 0.50,
      clearcoatRoughness: 0.20,
      envMapIntensity: 1.75,
      side: THREE.DoubleSide,
    });
    this.armcoMaterial.colorNode = texture(armcoTex, vec2(uv().x, uv().y)).rgb.mul(vec3(0.92, 0.96, 1.02)).mul(cloudShade);

    this.armcoPostMaterial = new THREE.MeshStandardNodeMaterial({
      color: 0x6c747c,
      roughness: 0.50,
      metalness: 0.75,
    });
    this.armcoPostGeo = new THREE.BoxGeometry(0.11, 1.35, 0.14);
    this.armcoPostGeo.translate(0, 0.42, 0);

    // Feature #10: Retroreflective Armco micro-prism delineator reflector tabs (white left, amber/red right)
    this.reflectorTabGeo = new THREE.BoxGeometry(0.06, 0.14, 0.18);
    this.reflectorTabGeo.translate(0, 0.96, 0);
    this.reflectorWhiteMat = new THREE.MeshPhysicalNodeMaterial({
      color: 0xf0f4f8,
      emissive: 0x384452,
      emissiveIntensity: 0.55,
      roughness: 0.18,
      metalness: 0.25,
      clearcoat: 1.0,
      retroreflectivity: 1.0,
    });
    this.reflectorAmberMat = new THREE.MeshPhysicalNodeMaterial({
      color: 0xff6218,
      emissive: 0x6e2006,
      emissiveIntensity: 0.65,
      roughness: 0.18,
      metalness: 0.25,
      clearcoat: 1.0,
      retroreflectivity: 1.0,
    });

    // --- 4. Razor-sharp FIA Debris / Catch Fencing (Gemini Diamond Mesh Alpha!) ---
    this.catchFenceMaterial = new THREE.MeshStandardNodeMaterial({
      map: catchFenceTex,
      alphaTest: 0.36,
      transparent: false,
      depthWrite: true,
      roughness: 0.42,
      metalness: 0.72,
      side: THREE.DoubleSide,
    });
    this.catchFenceMaterial.colorNode = texture(catchFenceTex, uv().mul(vec2(1.8, 1.6))).rgb.mul(0.82);
    this.catchFenceMaterial.opacityNode = texture(catchFenceTex, uv().mul(vec2(1.8, 1.6))).a;

    this.catchPostMaterial = new THREE.MeshStandardNodeMaterial({
      color: 0x4b5258,
      roughness: 0.44,
      metalness: 0.78,
    });
    this.catchPostGeo = new THREE.CylinderGeometry(0.048, 0.055, 3.85, 6);
    this.catchPostGeo.translate(0, 1.78, 0);

    // --- 5. Roadside Verge Skirt: Short Mowed Emerald Turf vs Wild Unmowed Eifel Meadow! ---
    this.vergeMaterial = new THREE.MeshPhysicalNodeMaterial({
      normalMap: assets.textures.eifelGrassNor,
      normalScale: new THREE.Vector2(1.35, 1.35),
      roughness: 0.88,
      diffuseRoughness: 0.88,
      metalness: 0.0,
    });
    const vRoadDist = attribute('aRoadDist', 'float');
    const vBiome = attribute('aBiome', 'float');
    const vGravel = attribute('aGravel', 'float');
    const vCut = attribute('aCutGrass', 'float');
    const cutCol = texture(assets.textures.eifelGrass, positionWorld.xz.mul(0.24)).rgb.mul(vec3(0.56, 0.98, 0.42));
    const wildCol = texture(assets.textures.eifelWildMeadow, positionWorld.xz.mul(0.18)).rgb.mul(vec3(0.62, 0.84, 0.44));
    const grassMacro = sin(positionWorld.x.mul(0.04).add(positionWorld.z.mul(0.03))).mul(0.12).add(0.94);
    const forestDuff = texture(assets.textures.forestDiff, positionWorld.xz.mul(0.16)).rgb.mul(vec3(0.26, 0.32, 0.18));
    const duffMix = smoothstep(float(12.0), float(32.0), vRoadDist).mul(vBiome.mul(0.45));
    const turfBlend = mix(wildCol, cutCol, vCut).mul(grassMacro);
    const baseGrass = mix(turfBlend, forestDuff, duffMix);
    const gravelCol = vec3(0.30, 0.28, 0.25).mul(
      sin(positionWorld.x.mul(1.7).add(positionWorld.z.mul(2.1))).mul(0.08).add(0.96),
    );
    this.vergeMaterial.colorNode = mix(baseGrass, gravelCol, vGravel).mul(cloudShade);

    // --- 6. Bridge deck underside concrete ---
    this.bridgeConcreteMaterial = new THREE.MeshStandardNodeMaterial({
      color: 0x6f706b,
      roughness: 0.90,
      metalness: 0.0,
    });

    // --- 7. Shared Props: Tire Barriers, Marshal Booths, Signs ---
    this.tireMaterial = new THREE.MeshStandardNodeMaterial({
      color: 0x1e2022,
      roughness: 0.92,
      metalness: 0.04,
    });
    const tireGeo = new THREE.CylinderGeometry(0.42, 0.42, 1.05, 10);
    tireGeo.translate(0, 0.52, 0);
    this.tireAsset = [{ geometry: tireGeo, material: this.tireMaterial, isFoliage: false }];

    this.marshalWallMat = new THREE.MeshStandardNodeMaterial({ color: 0xe6e4dc, roughness: 0.80, metalness: 0.05 });
    this.marshalWindowMat = new THREE.MeshStandardNodeMaterial({ color: 0x1c2630, roughness: 0.25, metalness: 0.45 });
    this.marshalOrangeMat = new THREE.MeshStandardNodeMaterial({ color: 0xd9561a, roughness: 0.55, metalness: 0.15 });
    const mbBody = new THREE.BoxGeometry(2.4, 2.3, 1.8);
    mbBody.translate(0, 1.15, 0);
    const mbRoof = new THREE.BoxGeometry(2.75, 0.22, 2.15);
    mbRoof.translate(0, 2.35, 0);
    const mbWin = new THREE.BoxGeometry(1.9, 0.72, 1.86);
    mbWin.translate(0, 1.55, 0);
    const mbRail = new THREE.BoxGeometry(2.6, 0.16, 0.12);
    mbRail.translate(0, 0.95, 1.05);
    this.marshalAsset = [
      { geometry: mbBody, material: this.marshalWallMat, isFoliage: false },
      { geometry: mbRoof, material: this.marshalOrangeMat, isFoliage: false },
      { geometry: mbWin, material: this.marshalWindowMat, isFoliage: false },
      { geometry: mbRail, material: this.marshalOrangeMat, isFoliage: false },
    ];

    this.signPostGeo = new THREE.CylinderGeometry(0.045, 0.05, 2.4, 6);
    this.signPostGeo.translate(0, 1.0, 0);
    this.signPostMat = new THREE.MeshStandardNodeMaterial({ color: 0x5c6268, roughness: 0.55, metalness: 0.72 });
    this.kmBoardGeo = new THREE.BoxGeometry(1.05, 1.32, 0.06);
    this.secBoardGeo = new THREE.BoxGeometry(2.55, 0.80, 0.06);
  }

  private getKmTexture(km: number): THREE.CanvasTexture {
    let t = this.kmTextures.get(km);
    if (!t) {
      t = createKmSignTexture(km);
      this.kmTextures.set(km, t);
    }
    return t;
  }

  private getSectionTexture(name: string, km: number): THREE.CanvasTexture {
    let t = this.sectionTextures.get(name);
    if (!t) {
      t = createSectionBoardTexture(name, km);
      this.sectionTextures.set(name, t);
    }
    return t;
  }

  public update(playerS: number, camPos: THREE.Vector3): void {
    const wrappedS = this.track.wrapS(playerS);
    const chunkLen = this.track.totalLength / this.chunkCount;
    const centerChunk = Math.floor(wrappedS / chunkLen) % this.chunkCount;

    const camMoved =
      Number.isNaN(this.lastCamX) || Math.hypot(camPos.x - this.lastCamX, camPos.z - this.lastCamZ) > 90;
    if (centerChunk === this.lastCenterChunk && !camMoved) return;
    this.lastCenterChunk = centerChunk;
    this.lastCamX = camPos.x;
    this.lastCamZ = camPos.z;

    const desired = new Set<number>();
    const nearSet = new Set<number>();
    const shadowSet = new Set<number>();

    for (let d = -CHUNKS_BEHIND; d <= CHUNKS_AHEAD; d++) {
      const idx = (centerChunk + d + this.chunkCount) % this.chunkCount;
      desired.add(idx);
      if (d >= -1 && d <= 3) nearSet.add(idx);
      if (d >= -1 && d <= 1) shadowSet.add(idx);
    }

    // Spatial proximity pass so opposite valley sections (Hatzenbach, Breidscheid, Karussell) render!
    const candidates: Array<{ idx: number; dist: number }> = [];
    for (let i = 0; i < this.chunkCount; i++) {
      if (desired.has(i)) continue;
      const cm = this.chunkMetas[i];
      const dist = Math.hypot(cm.cx - camPos.x, cm.cz - camPos.z);
      if (dist <= SPATIAL_RADIUS) {
        candidates.push({ idx: i, dist });
      }
    }
    candidates.sort((a, b) => a.dist - b.dist);
    for (let i = 0; i < Math.min(MAX_SPATIAL_CHUNKS, candidates.length); i++) {
      desired.add(candidates[i].idx);
    }

    for (const [idx, rec] of this.chunks) {
      if (!desired.has(idx)) {
        this.scene.remove(rec.group);
        for (const g of rec.geometries) g.dispose();
        for (const m of rec.materials) m.dispose();
        this.chunks.delete(idx);
      }
    }

    for (const idx of desired) {
      if (!this.chunks.has(idx)) {
        const rec = this.buildChunk(idx);
        this.chunks.set(idx, rec);
        this.scene.add(rec.group);
      }
    }

    for (const rec of this.chunks.values()) {
      // Feature #15a: Overlap near (ProcThreeTree) & far (LOD1) at boundary chunks so dither crossfades seamlessly!
      const isNear = nearSet.has(rec.index);
      const dRaw = Math.abs(rec.index - centerChunk);
      const dWrap = Math.min(dRaw, this.chunkCount - dRaw);
      rec.nearGroup.visible = isNear;
      rec.farGroup.visible = !isNear || dWrap === 3 || dWrap === 1;
      const castSh = shadowSet.has(rec.index);
      for (const inst of rec.shadowCasters) inst.castShadow = castSh;
    }
  }

  private barrierMargin(sample: TrackSample, side: number): number {
    if (sample.bridge > 0.4) return 1.05;
    const secName = this.track.meta.sections[sample.sectionIdx]?.name.toLowerCase() ?? '';
    const isRunoffZone =
      secName.includes('aremberg') ||
      secName.includes('adenauer') ||
      secName.includes('wehrseifen') ||
      secName.includes('brünnchen') ||
      secName.includes('eschbach') ||
      secName.includes('hohenrain') ||
      secName.includes('pflanzgarten');
    if (isRunoffZone && ((sample.curvature > 0.004 && side < 0) || (sample.curvature < -0.004 && side > 0))) {
      return 5.4;
    }
    return 2.15;
  }

  private buildChunk(chunkIdx: number): ChunkRecord {
    const cm = this.chunkMetas[chunkIdx];
    const group = new THREE.Group();
    group.name = `nring_chunk_${chunkIdx}`;
    const nearGroup = new THREE.Group();
    const farGroup = new THREE.Group();
    group.add(nearGroup, farGroup);

    const geometries: THREE.BufferGeometry[] = [];
    const materials: THREE.Material[] = [];
    const shadowCasters: THREE.InstancedMesh[] = [];

    const { sStart, sEnd } = cm;

    // 1. 13-column tarmac + Karussell bowl ribbon
    const roadGeo = this.buildRoadGeometry(sStart, sEnd);
    geometries.push(roadGeo);
    const roadMesh = new THREE.Mesh(roadGeo, this.roadMaterial);
    roadMesh.receiveShadow = true;
    roadMesh.castShadow = false;
    group.add(roadMesh);

    // 2. Left & right verge skirts merging into global EU-DEM
    for (const side of [-1, 1] as const) {
      const vergeGeo = this.buildVergeGeometry(sStart, sEnd, side);
      geometries.push(vergeGeo);
      const vergeMesh = new THREE.Mesh(vergeGeo, this.vergeMaterial);
      vergeMesh.receiveShadow = true;
      vergeMesh.castShadow = false;
      group.add(vergeMesh);
    }

    // 3. Bridge underside box deck if any bridge samples in this chunk
    const bridgeGeo = this.buildBridgeDeckGeometry(sStart, sEnd);
    if (bridgeGeo) {
      geometries.push(bridgeGeo);
      const bridgeMesh = new THREE.Mesh(bridgeGeo, this.bridgeConcreteMaterial);
      bridgeMesh.receiveShadow = true;
      bridgeMesh.castShadow = true;
      group.add(bridgeMesh);
    }

    // 4. 3D beveled red-and-white kerbs
    for (const side of [-1, 1] as const) {
      const kGeo = this.buildKerbGeometry(sStart, sEnd, side);
      if (kGeo) {
        geometries.push(kGeo);
        const kMesh = new THREE.Mesh(kGeo, this.kerbMaterial);
        kMesh.receiveShadow = true;
        group.add(kMesh);
      }
    }

    // 5. Continuous triple-stack Armco guardrails + instanced I-posts + retroreflective delineator tabs
    const armcoPostMats: THREE.Matrix4[] = [];
    const reflWhiteMats: THREE.Matrix4[] = [];
    const reflAmberMats: THREE.Matrix4[] = [];
    for (const side of [-1, 1] as const) {
      const aGeo = this.buildArmcoGeometry(sStart, sEnd, side, armcoPostMats, side < 0 ? reflWhiteMats : reflAmberMats);
      geometries.push(aGeo);
      const aMesh = new THREE.Mesh(aGeo, this.armcoMaterial);
      aMesh.receiveShadow = true;
      aMesh.castShadow = true;
      group.add(aMesh);
    }
    if (armcoPostMats.length > 0) {
      const postInst = new THREE.InstancedMesh(this.armcoPostGeo, this.armcoPostMaterial, armcoPostMats.length);
      for (let i = 0; i < armcoPostMats.length; i++) postInst.setMatrixAt(i, armcoPostMats[i]);
      postInst.instanceMatrix.needsUpdate = true;
      computeInstancedBounds(postInst);
      group.add(postInst);
    }
    if (reflWhiteMats.length > 0) {
      const rw = new THREE.InstancedMesh(this.reflectorTabGeo, this.reflectorWhiteMat, reflWhiteMats.length);
      for (let i = 0; i < reflWhiteMats.length; i++) rw.setMatrixAt(i, reflWhiteMats[i]);
      rw.instanceMatrix.needsUpdate = true;
      computeInstancedBounds(rw);
      group.add(rw);
    }
    if (reflAmberMats.length > 0) {
      const ra = new THREE.InstancedMesh(this.reflectorTabGeo, this.reflectorAmberMat, reflAmberMats.length);
      for (let i = 0; i < reflAmberMats.length; i++) ra.setMatrixAt(i, reflAmberMats[i]);
      ra.instanceMatrix.needsUpdate = true;
      computeInstancedBounds(ra);
      group.add(ra);
    }

    // 6. FIA catch fences where flagged
    const catchPostMats: THREE.Matrix4[] = [];
    for (const side of [-1, 1] as const) {
      const cfGeo = this.buildCatchFenceGeometry(sStart, sEnd, side, catchPostMats);
      if (cfGeo) {
        geometries.push(cfGeo);
        const cfMesh = new THREE.Mesh(cfGeo, this.catchFenceMaterial);
        cfMesh.receiveShadow = false;
        cfMesh.castShadow = false;
        group.add(cfMesh);
      }
    }
    if (catchPostMats.length > 0) {
      const cpInst = new THREE.InstancedMesh(this.catchPostGeo, this.catchPostMaterial, catchPostMats.length);
      for (let i = 0; i < catchPostMats.length; i++) cpInst.setMatrixAt(i, catchPostMats[i]);
      cpInst.instanceMatrix.needsUpdate = true;
      computeInstancedBounds(cpInst);
      group.add(cpInst);
    }

    // 7. KM markers, Section name boards, Marshal booths, Tire barriers & OSM-gated Eifel forest
    this.populateSignsAndStructures(chunkIdx, sStart, sEnd, group, materials);
    this.populateForestProps(chunkIdx, sStart, sEnd, nearGroup, farGroup, geometries, shadowCasters);

    return { index: chunkIdx, group, nearGroup, farGroup, geometries, materials, shadowCasters };
  }

  private buildRoadGeometry(sStart: number, sEnd: number): THREE.BufferGeometry {
    const cols = LATERAL_NORMS.length;
    const verts = new Float32Array((ROAD_SEGS + 1) * cols * 3);
    const uvs = new Float32Array((ROAD_SEGS + 1) * cols * 2);
    const aKar = new Float32Array((ROAD_SEGS + 1) * cols);
    const aGraf = new Float32Array((ROAD_SEGS + 1) * cols);
    const aLat = new Float32Array((ROAD_SEGS + 1) * cols);
    const aSNorm = new Float32Array((ROAD_SEGS + 1) * cols);
    const indices: number[] = [];

    for (let i = 0; i <= ROAD_SEGS; i++) {
      const s = sStart + (i / ROAD_SEGS) * (sEnd - sStart);
      const sNorm = this.track.wrapS(s) / this.track.totalLength;
      const sample = this.track.sampleRoad(s);
      const vCoord = s / 16.0;
      for (let j = 0; j < cols; j++) {
        const ln = LATERAL_NORMS[j];
        const lat = ln * sample.halfWidth;
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = this.track.roadElevationAt(sample, lat) + 0.04;
        const k = i * cols + j;
        verts[k * 3] = wx;
        verts[k * 3 + 1] = wy;
        verts[k * 3 + 2] = wz;
        uvs[k * 2] = ln * 0.5 + 0.5;
        uvs[k * 2 + 1] = vCoord;
        aKar[k] = sample.karussell;
        aGraf[k] = sample.graffiti;
        aLat[k] = ln;
        aSNorm[k] = sNorm;
      }
    }

    for (let i = 0; i < ROAD_SEGS; i++) {
      for (let j = 0; j < cols - 1; j++) {
        const a = i * cols + j;
        const b = a + 1;
        const c = (i + 1) * cols + j;
        const d = c + 1;
        // (b-a) x (c-a) = right x forward = +Y (upward normals!)
        indices.push(a, b, c, b, d, c);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setAttribute('aKarussell', new THREE.BufferAttribute(aKar, 1));
    geo.setAttribute('aGraffiti', new THREE.BufferAttribute(aGraf, 1));
    geo.setAttribute('aLatNorm', new THREE.BufferAttribute(aLat, 1));
    geo.setAttribute('aSNorm', new THREE.BufferAttribute(aSNorm, 1));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  }

  private buildVergeGeometry(sStart: number, sEnd: number, side: -1 | 1): THREE.BufferGeometry {
    const cols = VERGE_DISTS.length;
    const verts = new Float32Array((VERGE_SEGS + 1) * cols * 3);
    const uvs = new Float32Array((VERGE_SEGS + 1) * cols * 2);
    const roadDistAttr = new Float32Array((VERGE_SEGS + 1) * cols);
    const biomeAttr = new Float32Array((VERGE_SEGS + 1) * cols);
    const gravelAttr = new Float32Array((VERGE_SEGS + 1) * cols);
    const cutGrassAttr = new Float32Array((VERGE_SEGS + 1) * cols);
    const indices: number[] = [];

    for (let i = 0; i <= VERGE_SEGS; i++) {
      const s = sStart + (i / VERGE_SEGS) * (sEnd - sStart);
      const sample = this.track.sampleRoad(s);
      const margin = this.barrierMargin(sample, side);
      const isGravelZone = margin > 3.6;

      for (let j = 0; j < cols; j++) {
        const off = VERGE_DISTS[j];
        const lat = side * (sample.halfWidth + off);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = this.track.terrainHeightAtRoad(s, lat, wx, wz);
        const lc = this.track.sampleLandcover(wx, wz);

        const k = i * cols + j;
        verts[k * 3] = wx;
        verts[k * 3 + 1] = wy;
        verts[k * 3 + 2] = wz;
        uvs[k * 2] = wx * 0.16;
        uvs[k * 2 + 1] = wz * 0.16;
        roadDistAttr[k] = Math.abs(lat);
        biomeAttr[k] = Math.min(1, Math.max(lc.conifer, lc.deciduous));
        gravelAttr[k] = isGravelZone && off > 0.6 && off < margin - 0.1 ? 0.92 : 0.0;
        // Trackside manicured emerald strip (<= 6.5 m) OR OSM `landuse=grass`!
        cutGrassAttr[k] = off <= 6.5 ? 1.0 : lc.grassClass > 0.78 ? 1.0 : 0.0;
      }
    }

    for (let i = 0; i < VERGE_SEGS; i++) {
      for (let j = 0; j < cols - 1; j++) {
        const a = i * cols + j;
        const b = a + 1;
        const c = (i + 1) * cols + j;
        const d = c + 1;
        // Ensure upward +Y normals on BOTH left (-1) and right (+1) verge skirts!
        if (side > 0) indices.push(a, b, c, b, d, c);
        else indices.push(a, c, b, b, c, d);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setAttribute('aRoadDist', new THREE.BufferAttribute(roadDistAttr, 1));
    geo.setAttribute('aBiome', new THREE.BufferAttribute(biomeAttr, 1));
    geo.setAttribute('aGravel', new THREE.BufferAttribute(gravelAttr, 1));
    geo.setAttribute('aCutGrass', new THREE.BufferAttribute(cutGrassAttr, 1));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  }

  private buildBridgeDeckGeometry(sStart: number, sEnd: number): THREE.BufferGeometry | null {
    let hasBridge = false;
    for (let i = 0; i <= 8; i++) {
      if (this.track.sampleRoad(sStart + (i / 8) * (sEnd - sStart)).bridge > 0.35) {
        hasBridge = true;
        break;
      }
    }
    if (!hasBridge) return null;

    const verts: number[] = [];
    const indices: number[] = [];
    const segs = 12;
    let cursor = 0;
    for (let i = 0; i < segs; i++) {
      const s0 = sStart + (i / segs) * (sEnd - sStart);
      const s1 = sStart + ((i + 1) / segs) * (sEnd - sStart);
      const p0 = this.track.sampleRoad(s0);
      const p1 = this.track.sampleRoad(s1);
      if (p0.bridge < 0.35 && p1.bridge < 0.35) continue;

      const w0 = p0.halfWidth + 1.25;
      const w1 = p1.halfWidth + 1.25;
      const depth = 1.6;
      const addV = (p: TrackSample, lat: number, dy: number) => {
        verts.push(p.pos.x + p.right.x * lat, p.pos.y + dy, p.pos.z + p.right.z * lat);
      };
      // Left wall, right wall, underside
      addV(p0, -w0, 0.15); addV(p0, -w0, -depth); addV(p1, -w1, 0.15); addV(p1, -w1, -depth);
      addV(p0, w0, 0.15); addV(p0, w0, -depth); addV(p1, w1, 0.15); addV(p1, w1, -depth);
      const c = cursor;
      indices.push(c, c + 1, c + 2, c + 1, c + 3, c + 2);
      indices.push(c + 4, c + 6, c + 5, c + 5, c + 6, c + 7);
      indices.push(c + 1, c + 5, c + 3, c + 3, c + 5, c + 7);
      cursor += 8;
    }
    if (verts.length === 0) return null;
    const uvs = new Float32Array((verts.length / 3) * 2);
    for (let i = 0; i < verts.length / 3; i++) {
      uvs[i * 2] = verts[i * 3] * 0.1;
      uvs[i * 2 + 1] = verts[i * 3 + 2] * 0.1;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }

  private buildKerbGeometry(sStart: number, sEnd: number, side: -1 | 1): THREE.BufferGeometry | null {
    const segs = ROAD_SEGS;
    const verts: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    let cursor = 0;

    for (let i = 0; i < segs; i++) {
      const s0 = sStart + (i / segs) * (sEnd - sStart);
      const s1 = sStart + ((i + 1) / segs) * (sEnd - sStart);
      const p0 = this.track.sampleRoad(s0);
      const p1 = this.track.sampleRoad(s1);
      const k0 = side < 0 ? p0.kerbL : p0.kerbR;
      const k1 = side < 0 ? p1.kerbL : p1.kerbR;
      if (k0 < 0.25 && k1 < 0.25) continue;

      const kw = 0.78;
      const kh = 0.08;
      const pushRow = (p: TrackSample, sVal: number) => {
        const innerLat = side * (p.halfWidth - 0.04);
        const midLat = side * (p.halfWidth + kw * 0.65);
        const outerLat = side * (p.halfWidth + kw);
        const yIn = this.track.roadElevationAt(p, innerLat) + 0.03;
        const yMid = yIn + kh;
        const yOut = yIn - 0.02;
        verts.push(
          p.pos.x + p.right.x * innerLat, yIn, p.pos.z + p.right.z * innerLat,
          p.pos.x + p.right.x * midLat, yMid, p.pos.z + p.right.z * midLat,
          p.pos.x + p.right.x * outerLat, yOut, p.pos.z + p.right.z * outerLat,
        );
        uvs.push(0, sVal, 0.65, sVal, 1, sVal);
      };
      pushRow(p0, s0);
      pushRow(p1, s1);
      const c = cursor;
      // Upward +Y normals for both left & right beveled kerbs
      if (side > 0) {
        indices.push(c, c + 1, c + 3, c + 1, c + 4, c + 3);
        indices.push(c + 1, c + 2, c + 4, c + 2, c + 5, c + 4);
      } else {
        indices.push(c, c + 3, c + 1, c + 1, c + 3, c + 4);
        indices.push(c + 1, c + 4, c + 2, c + 2, c + 4, c + 5);
      }
      cursor += 6;
    }

    if (verts.length === 0) return null;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }

  private buildArmcoGeometry(
    sStart: number,
    sEnd: number,
    side: -1 | 1,
    postMats: THREE.Matrix4[],
    reflMats: THREE.Matrix4[],
  ): THREE.BufferGeometry {
    const segs = 22;
    const verts = new Float32Array((segs + 1) * 2 * 3);
    const uvs = new Float32Array((segs + 1) * 2 * 2);
    const indices: number[] = [];
    const dummy = new THREE.Object3D();

    for (let i = 0; i <= segs; i++) {
      const s = sStart + (i / segs) * (sEnd - sStart);
      const sample = this.track.sampleRoad(s);
      const margin = this.barrierMargin(sample, side);
      const lat = side * (sample.halfWidth + margin);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const groundY =
        sample.bridge > 0.35
          ? this.track.roadElevationAt(sample, side * sample.halfWidth) + 0.05
          : this.track.terrainHeightAtRoad(s, lat, wx, wz);

      const k = i * 2;
      verts[k * 3] = wx; verts[k * 3 + 1] = groundY + 0.22; verts[k * 3 + 2] = wz;
      verts[(k + 1) * 3] = wx; verts[(k + 1) * 3 + 1] = groundY + 1.05; verts[(k + 1) * 3 + 2] = wz;
      uvs[k * 2] = s / 4.2; uvs[k * 2 + 1] = 0;
      uvs[(k + 1) * 2] = s / 4.2; uvs[(k + 1) * 2 + 1] = 1;

      if (i < segs) {
        const a = i * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        indices.push(a, c, b, b, c, d);
        dummy.position.set(wx + sample.right.x * side * 0.14, groundY, wz + sample.right.z * side * 0.14);
        dummy.rotation.set(0, Math.atan2(-sample.tangent.x, -sample.tangent.z), 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        postMats.push(dummy.matrix.clone());
        if (i % 3 === 0) {
          dummy.position.set(wx - sample.right.x * side * 0.06, groundY, wz - sample.right.z * side * 0.06);
          dummy.updateMatrix();
          reflMats.push(dummy.matrix.clone());
        }
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }

  private buildCatchFenceGeometry(
    sStart: number,
    sEnd: number,
    side: -1 | 1,
    postMats: THREE.Matrix4[],
  ): THREE.BufferGeometry | null {
    const segs = 18;
    const verts: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];
    const dummy = new THREE.Object3D();
    let cursor = 0;

    for (let i = 0; i < segs; i++) {
      const s0 = sStart + (i / segs) * (sEnd - sStart);
      const s1 = sStart + ((i + 1) / segs) * (sEnd - sStart);
      const p0 = this.track.sampleRoad(s0);
      const p1 = this.track.sampleRoad(s1);
      const f0 = side < 0 ? p0.catchFenceL : p0.catchFenceR;
      const f1 = side < 0 ? p1.catchFenceL : p1.catchFenceR;
      if (f0 < 0.35 && f1 < 0.35) continue;

      const pushCol = (p: TrackSample, sVal: number) => {
        const margin = this.barrierMargin(p, side) + 0.45;
        const lat = side * (p.halfWidth + margin);
        const wx = p.pos.x + p.right.x * lat;
        const wz = p.pos.z + p.right.z * lat;
        const gY =
          p.bridge > 0.35
            ? this.track.roadElevationAt(p, side * p.halfWidth) + 0.05
            : this.track.terrainHeightAtRoad(sVal, lat, wx, wz);
        // Angled inward debris overhang on top 0.85m
        const topLat = lat - side * 0.55;
        const tx = p.pos.x + p.right.x * topLat;
        const tz = p.pos.z + p.right.z * topLat;
        verts.push(wx, gY + 0.85, wz, tx, gY + 3.95, tz);
        uvs.push(sVal / 3.2, 0, sVal / 3.2, 1.4);
        return { wx, gY, wz };
      };
      const c0 = pushCol(p0, s0);
      pushCol(p1, s1);
      const k = cursor;
      indices.push(k, k + 2, k + 1, k + 1, k + 2, k + 3);
      cursor += 4;

      if (i % 1 === 0) {
        dummy.position.set(c0.wx + p0.right.x * side * 0.1, c0.gY, c0.wz + p0.right.z * side * 0.1);
        dummy.rotation.set(0, Math.atan2(-p0.tangent.x, -p0.tangent.z), 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        postMats.push(dummy.matrix.clone());
      }
    }

    if (verts.length === 0) return null;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    return geo;
  }

  private populateSignsAndStructures(
    chunkIdx: number,
    sStart: number,
    sEnd: number,
    group: THREE.Group,
    materials: THREE.Material[],
  ): void {
    // 1. Official KM Marker Signs (1..20 km)
    for (const km of this.track.meta.kmMarkers) {
      if (km.s >= sStart && km.s < sEnd) {
        const sample = this.track.sampleRoad(km.s);
        const side = -1; // Driver's left (like KlostertalKmSign.jpg)
        const lat = side * (sample.halfWidth + this.barrierMargin(sample, side) + 0.85);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = this.track.terrainHeightAtRoad(km.s, lat, wx, wz);

        const sg = new THREE.Group();
        sg.position.set(wx, wy, wz);
        sg.rotation.y = Math.atan2(-sample.tangent.x, -sample.tangent.z);
        const post = new THREE.Mesh(this.signPostGeo, this.signPostMat);
        const boardMat = new THREE.MeshPhysicalNodeMaterial({
          map: this.getKmTexture(km.km),
          roughness: 0.36,
          metalness: 0.14,
          clearcoat: 0.65,
          retroreflectivity: 0.90,
        });
        materials.push(boardMat);
        const board = new THREE.Mesh(this.kmBoardGeo, boardMat);
        board.position.set(0, 2.05, 0.04);
        sg.add(post, board);
        group.add(sg);
      }
    }

    // 2. Named Corner Signboards
    for (const sec of this.track.meta.sections) {
      if (sec.sStart >= sStart && sec.sStart < sEnd) {
        const sample = this.track.sampleRoad(sec.sStart + 6);
        const side = 1;
        const lat = side * (sample.halfWidth + this.barrierMargin(sample, side) + 1.85);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = this.track.terrainHeightAtRoad(sec.sStart + 6, lat, wx, wz);

        const sg = new THREE.Group();
        sg.position.set(wx, wy, wz);
        sg.rotation.y = Math.atan2(-sample.tangent.x, -sample.tangent.z);
        const postL = new THREE.Mesh(this.signPostGeo, this.signPostMat);
        postL.position.x = -0.85;
        const postR = new THREE.Mesh(this.signPostGeo, this.signPostMat);
        postR.position.x = 0.85;
        const mat = new THREE.MeshPhysicalNodeMaterial({
          map: this.getSectionTexture(sec.name, sec.kmMark),
          roughness: 0.40,
          metalness: 0.14,
          clearcoat: 0.60,
          retroreflectivity: 0.85,
        });
        materials.push(mat);
        const board = new THREE.Mesh(this.secBoardGeo, mat);
        board.position.set(0, 2.15, 0.05);
        sg.add(postL, postR, board);
        group.add(sg);
      }
    }

    // 3. Marshal Posts (every ~7 chunks ≈ 560 m)
    if (chunkIdx % 7 === 2) {
      const s = (sStart + sEnd) * 0.5;
      const sample = this.track.sampleRoad(s);
      if (sample.bridge < 0.3) {
        const side = chunkIdx % 14 === 2 ? -1 : 1;
        const lat = side * (sample.halfWidth + this.barrierMargin(sample, side) + 2.4);
        const wx = sample.pos.x + sample.right.x * lat;
        const wz = sample.pos.z + sample.right.z * lat;
        const wy = this.track.terrainHeightAtRoad(s, lat, wx, wz);
        const mg = new THREE.Group();
        mg.position.set(wx, wy - 0.15, wz);
        mg.rotation.y = Math.atan2(-sample.right.x * side, -sample.right.z * side);
        for (const p of this.marshalAsset) {
          const m = new THREE.Mesh(p.geometry, p.material);
          m.castShadow = true;
          m.receiveShadow = true;
          mg.add(m);
        }
        group.add(mg);
      }
    }

    // 4. Tire barrier stacks on tight outer braking zones
    const tireMatrices: THREE.Matrix4[] = [];
    const dummy = new THREE.Object3D();
    for (let i = 0; i < 16; i++) {
      const s = sStart + (i / 16) * (sEnd - sStart);
      const sample = this.track.sampleRoad(s);
      if (Math.abs(sample.curvature) < 0.0085 || sample.bridge > 0.3) continue;
      const side = sample.curvature > 0 ? -1 : 1; // outside wall
      const lat = side * (sample.halfWidth + this.barrierMargin(sample, side) - 0.52);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      const wy = this.track.terrainHeightAtRoad(s, lat, wx, wz);
      dummy.position.set(wx, wy - 0.05, wz);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      tireMatrices.push(dummy.matrix.clone());
    }
    if (tireMatrices.length > 0) {
      const ti = new THREE.InstancedMesh(this.tireAsset[0].geometry, this.tireMaterial, tireMatrices.length);
      for (let i = 0; i < tireMatrices.length; i++) ti.setMatrixAt(i, tireMatrices[i]);
      ti.instanceMatrix.needsUpdate = true;
      computeInstancedBounds(ti);
      group.add(ti);
    }
  }

  private populateForestProps(
    chunkIdx: number,
    sStart: number,
    sEnd: number,
    nearGroup: THREE.Group,
    farGroup: THREE.Group,
    _geometries: THREE.BufferGeometry[],
    shadowCasters: THREE.InstancedMesh[],
  ): void {
    const rand = seededRandom(chunkIdx * 48271 + 1927);
    const dummy = new THREE.Object3D();

    const pineV0: THREE.Matrix4[] = [];
    const pineV1: THREE.Matrix4[] = [];
    const pineAll: THREE.Matrix4[] = [];
    const beechGreenMats: THREE.Matrix4[] = [];
    const beechAutumnMats: THREE.Matrix4[] = [];
    const oakRussetMats: THREE.Matrix4[] = [];
    const birchGoldMats: THREE.Matrix4[] = [];
    const oakAll: THREE.Matrix4[] = [];
    const larchAll: THREE.Matrix4[] = [];
    const bushDenseMats: THREE.Matrix4[] = [];
    const bushAutumnMats: THREE.Matrix4[] = [];
    const fernMats: THREE.Matrix4[] = [];
    const rockMats: THREE.Matrix4[] = [];
    const branchMats: THREE.Matrix4[] = [];

    const push = (arr: THREE.Matrix4[], x: number, y: number, z: number, sx: number, sy: number, sz: number, ry: number) => {
      dummy.position.set(x, y, z);
      dummy.rotation.set((rand() - 0.5) * 0.05, ry, (rand() - 0.5) * 0.05);
      dummy.scale.set(sx, sy, sz);
      dummy.updateMatrix();
      arr.push(dummy.matrix.clone());
    };

    // 1. Exact OSM-guided ProcThreeTree Eifel forest (115 high-detail trees/chunk + 32k global impostors!)
    for (let i = 0; i < 115; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = this.track.sampleRoad(s);
      if (sample.bridge > 0.35) continue;

      const side = rand() < 0.5 ? -1 : 1;
      const minClear = sample.halfWidth + this.barrierMargin(sample, side) + 3.0;
      const latDist = minClear + Math.pow(rand(), 1.10) * 56.0;
      const lat = side * latDist;
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;

      // Never let a tree from a nearby chunk swing onto tight switchback tarmac!
      if (this.track.distanceToTrack(wx, wz).dist < sample.halfWidth + 4.4) continue;

      const lc = this.track.sampleLandcover(wx, wz);
      const forestAmt = Math.max(lc.conifer, lc.deciduous);
      // Keep open mowed/farmland fields authentically open!
      if (forestAmt < 0.14 && lc.bush < 0.35) continue;
      if (forestAmt < 0.32 && rand() > 0.35) continue;

      const wy = this.track.terrainHeightAtRoad(s, lat, wx, wz);
      const cProb = lc.conifer / Math.max(0.01, lc.conifer + lc.deciduous);
      const pick = rand();

      if (pick < cProb * 0.92) {
        // Norway Spruce (deep cool blue-emerald conifer)
        const h = 15.0 + rand() * 14.5;
        const w = h * (0.78 + rand() * 0.24);
        push(pineAll, wx, wy - 0.45, wz, w, h, w, rand() * Math.PI * 2);
        const m = pineAll[pineAll.length - 1];
        if (rand() < 0.5) pineV0.push(m);
        else pineV1.push(m);
      } else {
        // Deciduous Eifel canopy: lime-moss beech + golden autumn beech + russet oak + silver birch!
        const dp = rand();
        const h = 10.5 + rand() * 9.0;
        const w = h * (0.92 + rand() * 0.28);
        if (dp < 0.42) {
          push(beechGreenMats, wx, wy - 0.35, wz, w, h, w, rand() * Math.PI * 2);
          oakAll.push(beechGreenMats[beechGreenMats.length - 1]);
        } else if (dp < 0.68) {
          push(beechAutumnMats, wx, wy - 0.35, wz, w, h, w, rand() * Math.PI * 2);
          larchAll.push(beechAutumnMats[beechAutumnMats.length - 1]);
        } else if (dp < 0.86) {
          push(oakRussetMats, wx, wy - 0.35, wz, w, h, w, rand() * Math.PI * 2);
          larchAll.push(oakRussetMats[oakRussetMats.length - 1]);
        } else {
          push(birchGoldMats, wx, wy - 0.35, wz, w * 0.85, h * 0.95, w * 0.85, rand() * Math.PI * 2);
          larchAll.push(birchGoldMats[birchGoldMats.length - 1]);
        }
      }
    }

    // 2. Exact OSM individual mapped trees (`natural=tree`) inside this chunk!
    const cm = this.chunkMetas[chunkIdx];
    for (const ot of this.track.world.osmTrees ?? []) {
      const [ox, , oz, leafType] = ot;
      if (Math.hypot(ox - cm.cx, oz - cm.cz) > 48) continue;
      const oy = this.track.sampleDemHeight(ox, oz);
      if (leafType === 0) {
        push(pineV0, ox, oy - 0.35, oz, 12.5, 17.5, 12.5, rand() * Math.PI * 2);
      } else {
        push(beechGreenMats, ox, oy - 0.3, oz, 12.0, 13.5, 12.0, rand() * Math.PI * 2);
      }
    }

    // 3. Lush OSM-guided bushes, scrub & hedgerows right behind Armco/catch-fences (52/chunk!)
    for (let i = 0; i < 52; i++) {
      const s = sStart + rand() * (sEnd - sStart);
      const sample = this.track.sampleRoad(s);
      if (sample.bridge > 0.35) continue;
      const side = rand() < 0.5 ? -1 : 1;
      const minClear = sample.halfWidth + this.barrierMargin(sample, side) + 1.25;
      const lat = side * (minClear + Math.pow(rand(), 1.35) * 18.0);
      const wx = sample.pos.x + sample.right.x * lat;
      const wz = sample.pos.z + sample.right.z * lat;
      // Guarantee zero bushes/ferns ever poke onto tarmac on tight switchbacks!
      if (this.track.distanceToTrack(wx, wz).dist < sample.halfWidth + 3.0) continue;
      const lc = this.track.sampleLandcover(wx, wz);
      if (lc.bush < 0.12 && Math.max(lc.conifer, lc.deciduous) < 0.18 && rand() > 0.30) continue;

      const wy = this.track.terrainHeightAtRoad(s, lat, wx, wz);
      const r = rand();
      if (r < 0.56) {
        push(bushDenseMats, wx, wy - 0.18, wz, 2.2 + rand() * 2.2, 1.8 + rand() * 1.9, 2.2 + rand() * 2.2, rand() * Math.PI * 2);
      } else if (r < 0.80) {
        push(bushAutumnMats, wx, wy - 0.18, wz, 2.0 + rand() * 1.9, 1.6 + rand() * 1.6, 2.0 + rand() * 1.9, rand() * Math.PI * 2);
      } else if (r < 0.90) {
        push(fernMats, wx, wy - 0.08, wz, 1.1 + rand() * 0.9, 0.8 + rand() * 0.65, 1.1 + rand() * 0.9, rand() * Math.PI * 2);
      } else if (r < 0.96) {
        push(rockMats, wx, wy - 0.18, wz, 0.7 + rand() * 1.0, 0.5 + rand() * 0.65, 0.7 + rand() * 1.0, rand() * Math.PI * 2);
      } else {
        push(branchMats, wx, wy - 0.04, wz, 1.2 + rand() * 0.9, 0.7 + rand() * 0.4, 1.2 + rand() * 0.9, rand() * Math.PI * 2);
      }
    }

    const addInst = (
      target: THREE.Group,
      asset: PropAsset,
      mats: THREE.Matrix4[],
      castShadow: boolean,
    ) => {
      if (mats.length === 0) return;
      for (const prim of asset) {
        const inst = new THREE.InstancedMesh(prim.geometry, prim.material, mats.length);
        for (let i = 0; i < mats.length; i++) inst.setMatrixAt(i, mats[i]);
        inst.instanceMatrix.needsUpdate = true;
        inst.receiveShadow = true;
        inst.castShadow = castShadow;
        computeInstancedBounds(inst);
        if (castShadow) shadowCasters.push(inst);
        target.add(inst);
      }
    };

    // High-detail near ProcThreeTree LOD0!
    addInst(nearGroup, this.procTrees.spruceA, pineV0, true);
    addInst(nearGroup, this.procTrees.spruceB, pineV1, true);
    addInst(nearGroup, this.procTrees.beechGreen, beechGreenMats, true);
    addInst(nearGroup, this.procTrees.beechAutumn, beechAutumnMats, true);
    addInst(nearGroup, this.procTrees.oakRusset, oakRussetMats, true);
    addInst(nearGroup, this.procTrees.birchGold, birchGoldMats, true);
    addInst(nearGroup, this.procTrees.bushDense, bushDenseMats, false);
    addInst(nearGroup, this.procTrees.bushAutumn, bushAutumnMats, false);
    addInst(nearGroup, this.assets.models.fern, fernMats, false);
    addInst(nearGroup, this.assets.models.rockMoss, rockMats, true);
    addInst(nearGroup, this.assets.models.dryBranch, branchMats, false);

    // Lightweight far LOD1
    addInst(farGroup, this.assets.models.pineLod1, pineAll, false);
    addInst(farGroup, this.assets.models.oakLod1, oakAll, false);
    addInst(farGroup, this.assets.models.larchLod1, larchAll, false);
  }
}
