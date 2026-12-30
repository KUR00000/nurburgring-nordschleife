import * as THREE from 'three/webgpu';
import {
  cameraPosition,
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
  vec3,
  vertexColor,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { EXRLoader } from 'three/addons/loaders/EXRLoader.js';
import { sunDirUniform, windTime } from './tslShared';

export interface PropPrimitive {
  geometry: THREE.BufferGeometry;
  material: THREE.MeshStandardNodeMaterial;
  isFoliage: boolean;
}

export type PropAsset = PropPrimitive[];

export interface LoadedAssets {
  hdri: {
    golden: THREE.DataTexture;
    cloudy: THREE.DataTexture;
  };
  textures: {
    road: THREE.DataTexture;
    roadNor: THREE.DataTexture;
    roadRough: THREE.DataTexture;
    grass: THREE.DataTexture;
    grassNor: THREE.DataTexture;
    forestDiff: THREE.DataTexture;
    forestNor: THREE.DataTexture;
    forestRough: THREE.DataTexture;
    cliffDiff: THREE.DataTexture;
    cliffNor: THREE.DataTexture;
    cliffRough: THREE.DataTexture;
    grassStrainsAtlas: THREE.DataTexture;
    grassStrainsNor: THREE.DataTexture;
    impostorSpruceAlbedo: THREE.DataTexture;
    impostorSpruceNor: THREE.DataTexture;
    impostorLarchAlbedo: THREE.DataTexture;
    impostorLarchNor: THREE.DataTexture;
    eifelSky: THREE.Texture;
    eifelGrass: THREE.Texture;
    eifelGrassNor: THREE.Texture;
    eifelAsphalt: THREE.Texture;
    eifelAsphaltNor: THREE.Texture;
    eifelAsphaltRough: THREE.Texture;
    eifelAutumnCanopy: THREE.Texture;
    eifelSpruceCanopy: THREE.Texture;
    nringKerb: THREE.Texture;
    nringKerbNor: THREE.Texture;
    nringArmco: THREE.Texture;
    nringArmcoNor: THREE.Texture;
    nringArmcoRough: THREE.Texture;
    nringFenceAlpha: THREE.Texture;
    nringKarussell: THREE.Texture;
    nringKarussellNor: THREE.Texture;
    nringKarussellRough: THREE.Texture;
    nringGraffitiAlpha: THREE.Texture;
    eifelHouse: THREE.Texture;
    eifelHouseNor: THREE.Texture;
    eifelSlate: THREE.Texture;
    eifelSlateNor: THREE.Texture;
    burgBasalt: THREE.Texture;
    burgBasaltNor: THREE.Texture;
    burgBasaltRough: THREE.Texture;
    eifelWildMeadow: THREE.Texture;
    eifelWildMeadowNor: THREE.Texture;
  };
  models: {
    pineV0: PropAsset;
    pineV1: PropAsset;
    pineV2: PropAsset;
    pineLod1: PropAsset;
    larchV0: PropAsset;
    larchV1: PropAsset;
    larchLod1: PropAsset;
    oakLod0: PropAsset;
    oakLod1: PropAsset;
    fern: PropAsset;
    shrub: PropAsset;
    rock: PropAsset;
    rockMoss: PropAsset;
    dryBranch: PropAsset;
    barkDebris: PropAsset;
    treeStump: PropAsset;
    fencePost: PropAsset;
  };
}

function configureHdrTexture(
  tex: THREE.DataTexture,
  maxAniso: number,
  isAlbedo: boolean,
  clampS = false,
  clampT = false,
): THREE.DataTexture {
  // OpenEXR textures are already stored in linear scene-referred float space!
  tex.colorSpace = isAlbedo ? THREE.LinearSRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = clampS ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  tex.wrapT = clampT ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  // HalfFloatType linear filtering works reliably across both WebGPU and WebGL2 fallbacks
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Pure TSL Golden Hour foliage material:
 *  - World-seeded wind gust + twig flutter in `positionNode`
 *  - Smooth volumetric conical canopy normals (or upward-biased fern normals) in `normalNode`
 *  - Explicit `opacityNode` from RGBA alpha cutout
 *  - Baked Blender `COLOR_0` volumetric AO * vertical lift in `colorNode`
 *  - View-dependent Golden Hour backlit subsurface rim scattering in `emissiveNode`!
 */
function buildFoliageNodeMaterial(
  srcMat: THREE.MeshStandardMaterial,
  hasVertexColors: boolean,
  swayAmount: number,
  isGroundPlant: boolean,
  tintRGB: [number, number, number],
): THREE.MeshSSSNodeMaterial {
  const mat = new THREE.MeshSSSNodeMaterial();
  mat.name = srcMat.name;
  mat.alphaTest = isGroundPlant ? 0.28 : 0.42;
  mat.transparent = false;
  mat.depthWrite = true;
  mat.side = THREE.DoubleSide;
  mat.shadowSide = THREE.DoubleSide;
  mat.metalness = 0.0;
  // Waxy damp leaves & conifer needles reflect cool-silver overcast sky light!
  mat.roughness = isGroundPlant ? 0.52 : 0.50;
  mat.diffuseRoughness = 0.62;
  mat.clearcoat = 0.38;
  mat.clearcoatRoughness = 0.28;
  mat.envMapIntensity = 0.90;
  mat.thicknessColorNode = vec3(0.45, 0.52, 0.20);
  mat.thicknessDistortionNode = float(0.24);
  mat.thicknessAmbientNode = float(0.08);
  mat.thicknessAttenuationNode = float(0.46);
  mat.thicknessPowerNode = float(2.5);
  mat.thicknessScaleNode = float(0.80);

  const mapTex = srcMat.map;
  if (mapTex) {
    mapTex.colorSpace = THREE.SRGBColorSpace;
    mat.map = mapTex;
  }
  if (srcMat.normalMap) {
    srcMat.normalMap.colorSpace = THREE.NoColorSpace;
    mat.normalMap = srcMat.normalMap;
    mat.normalScale.set(0.85, 0.85);
  }

  // Wind sway driven by shared global `windTime` uniform + world-space instance seed
  const hWeight = pow(positionLocal.y.clamp(0.0, 1.0), float(isGroundPlant ? 1.65 : 1.4));
  const instSeed = positionWorld.x.mul(0.17).add(positionWorld.z.mul(0.13));
  const gust = sin(
    windTime.mul(1.38).add(instSeed).add(positionLocal.x.mul(2.1)).add(positionLocal.z.mul(1.7)),
  );
  const flutter = sin(
    windTime.mul(3.05).add(instSeed.mul(2.0)).add(positionLocal.y.mul(5.0)),
  ).mul(0.32);
  const sway = gust.add(flutter).mul(float(swayAmount)).mul(hWeight);

  mat.positionNode = positionLocal.add(vec3(sway, float(0.0), sway.mul(0.62)));

  if (isGroundPlant) {
    mat.normalNode = normalize(mix(normalLocal, vec3(0.0, 1.0, 0.0), float(0.76)));
  } else {
    const canopyDir = normalize(vec3(positionLocal.x, float(0.38), positionLocal.z.add(0.001)));
    mat.normalNode = normalize(mix(normalLocal, canopyDir, float(0.68)));
  }

  if (mapTex) {
    const texSample = texture(mapTex, uv());
    const tinted = texSample.rgb.mul(vec3(tintRGB[0], tintRGB[1], tintRGB[2]));
    const vAo = mix(
      float(isGroundPlant ? 0.42 : 0.36),
      float(1.18),
      smoothstep(float(0.0), float(0.85), positionLocal.y),
    );
    const aoColor = hasVertexColors ? tinted.mul(vertexColor().rgb.max(vec3(0.30))) : tinted;
    mat.colorNode = aoColor.mul(vAo);
    mat.opacityNode = texSample.a;

    // Translucent damp leaf light refraction through outer canopy tips
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const backLit = pow(max(float(0.0), dot(viewDir, sunDirUniform.negate())), float(2.5));
    const tipMask = smoothstep(float(0.28), float(1.0), positionLocal.y);
    mat.emissiveNode = aoColor
      .mul(vec3(0.24, 0.28, 0.12))
      .mul(backLit.mul(0.48).add(0.06))
      .mul(tipMask);
  } else {
    mat.colorNode = vec3(0.12, 0.22, 0.08);
  }

  return mat;
}

function buildOpaqueNodeMaterial(
  srcMat: THREE.MeshStandardMaterial,
  fallbackColor: number,
  roughnessMin: number,
): THREE.MeshPhysicalNodeMaterial {
  const mat = new THREE.MeshPhysicalNodeMaterial();
  mat.name = srcMat.name;
  mat.diffuseRoughness = 0.90; // EON rough diffuse BRDF removes plastic sheen from dry bark & rock
  if (srcMat.map) {
    srcMat.map.colorSpace = THREE.SRGBColorSpace;
    mat.map = srcMat.map;
  } else {
    mat.color.setHex(fallbackColor);
  }
  if (srcMat.normalMap) {
    srcMat.normalMap.colorSpace = THREE.NoColorSpace;
    mat.normalMap = srcMat.normalMap;
    mat.normalScale.copy(srcMat.normalScale);
  }
  if (srcMat.roughnessMap) {
    srcMat.roughnessMap.colorSpace = THREE.NoColorSpace;
    mat.roughnessMap = srcMat.roughnessMap;
  }
  if (srcMat.aoMap) {
    mat.aoMap = srcMat.aoMap;
  }
  mat.color.copy(srcMat.color);
  mat.transparent = false;
  mat.alphaTest = 0;
  mat.depthWrite = true;
  mat.side = THREE.FrontSide;
  mat.metalness = Math.min(srcMat.metalness ?? 0, 0.04);
  mat.roughness = Math.max(srcMat.roughness ?? 0.90, roughnessMin);
  mat.envMapIntensity = 0.45;
  return mat;
}

function extractMultiPrimitiveAsset(
  scene: THREE.Group,
  options: {
    fallbackColor: number;
    swayAmount?: number;
    isGroundPlant?: boolean;
    forceOpaque?: boolean;
    roughnessMin?: number;
    maxAniso: number;
    foliageTint?: [number, number, number];
  },
): PropAsset {
  scene.updateMatrixWorld(true);
  const rawMeshes: THREE.Mesh[] = [];
  scene.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) rawMeshes.push(child as THREE.Mesh);
  });

  if (rawMeshes.length === 0) {
    return [
      {
        geometry: new THREE.BoxGeometry(1, 1, 1),
        material: new THREE.MeshStandardNodeMaterial({
          color: options.fallbackColor,
          roughness: 0.9,
        }),
        isFoliage: false,
      },
    ];
  }

  const combinedBox = new THREE.Box3();
  const clonedGeos: THREE.BufferGeometry[] = [];
  for (const m of rawMeshes) {
    const g = m.geometry.clone();
    g.applyMatrix4(m.matrixWorld);
    if (!g.attributes.normal) g.computeVertexNormals();
    g.computeBoundingBox();
    if (g.boundingBox) combinedBox.union(g.boundingBox);
    clonedGeos.push(g);
  }

  const height = Math.max(0.001, combinedBox.max.y - combinedBox.min.y);
  const cx = 0.5 * (combinedBox.min.x + combinedBox.max.x);
  const cz = 0.5 * (combinedBox.min.z + combinedBox.max.z);
  const invH = 1.0 / height;

  const primitives: PropAsset = [];
  for (let i = 0; i < rawMeshes.length; i++) {
    const mesh = rawMeshes[i];
    const geo = clonedGeos[i];
    geo.translate(-cx, -combinedBox.min.y, -cz);
    geo.scale(invH, invH, invH);
    geo.computeBoundingBox();
    geo.computeBoundingSphere();

    if (geo.attributes.color_1) {
      geo.setAttribute('color', geo.attributes.color_1);
      geo.deleteAttribute('color_1');
    }

    const srcMat = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    const stdMat = (srcMat as THREE.MeshStandardMaterial).isMeshStandardMaterial
      ? (srcMat as THREE.MeshStandardMaterial)
      : new THREE.MeshStandardMaterial({ color: options.fallbackColor, roughness: 0.9 });

    const matName = (stdMat.name || '').toLowerCase();
    const isFoliage =
      !options.forceOpaque &&
      (stdMat.alphaTest > 0.01 ||
        stdMat.transparent ||
        matName.includes('bough') ||
        matName.includes('leaf') ||
        matName.includes('leaves') ||
        matName.includes('fern') ||
        matName.includes('shrub'));

    if (stdMat.map) {
      stdMat.map.colorSpace = THREE.SRGBColorSpace;
      stdMat.map.anisotropy = Math.min(8, options.maxAniso);
    }
    if (stdMat.normalMap) {
      stdMat.normalMap.colorSpace = THREE.NoColorSpace;
      stdMat.normalMap.anisotropy = Math.min(4, options.maxAniso);
    }

    const mat = isFoliage
      ? buildFoliageNodeMaterial(
          stdMat,
          Boolean(geo.attributes.color),
          options.swayAmount ?? 0.013,
          options.isGroundPlant ?? false,
          options.foliageTint ?? [0.80, 0.96, 0.62],
        )
      : buildOpaqueNodeMaterial(
          stdMat,
          options.fallbackColor,
          options.roughnessMin ?? 0.88,
        );

    primitives.push({ geometry: geo, material: mat, isFoliage });
  }

  return primitives;
}

export async function loadAssetBank(
  maxAnisotropy: number,
  onProgress?: (pct: number, label: string) => void,
): Promise<LoadedAssets> {
  const gltfLoader = new GLTFLoader();
  const hdrLoader = new HDRLoader();
  const exrLoader = new EXRLoader();
  const texLoader = new THREE.TextureLoader();
  exrLoader.setDataType(THREE.HalfFloatType);

  const tasks: Array<{ label: string; run: () => Promise<unknown> }> = [
    { label: 'Overcast Eifel 2K HDRI…', run: () => hdrLoader.loadAsync('/assets/hdri/alps_cloudy_2k.hdr') },
    { label: 'Golden hour 2K HDRI…', run: () => hdrLoader.loadAsync('/assets/hdri/alps_golden_2k.hdr') },
    { label: 'HDR asphalt diffuse EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/road_asphalt.exr') },
    { label: 'HDR asphalt normal EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/road_asphalt_nor.exr') },
    { label: 'HDR asphalt roughness EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/road_asphalt_rough.exr') },
    { label: 'HDR meadow grass EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/terrain_grass.exr') },
    { label: 'HDR grass normal EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/terrain_grass_nor.exr') },
    { label: 'HDR forest floor EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/forest_floor_diff.exr') },
    { label: 'HDR forest normal EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/forest_floor_nor.exr') },
    { label: 'HDR forest roughness EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/forest_floor_rough.exr') },
    { label: 'HDR limestone cliff EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/cliff_diff.exr') },
    { label: 'HDR cliff normal EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/cliff_nor.exr') },
    { label: 'HDR cliff roughness EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/cliff_rough.exr') },
    { label: 'HDR 4-strain grass atlas EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/grass_strains_atlas.exr') },
    { label: 'HDR grass blade normal EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/grass_strains_nor.exr') },
    { label: 'Spruce impostor atlas EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/impostor_spruce_albedo.exr') },
    { label: 'Spruce impostor normal EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/impostor_spruce_nor.exr') },
    { label: 'Larch impostor atlas EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/impostor_larch_albedo.exr') },
    { label: 'Larch impostor normal EXR…', run: () => exrLoader.loadAsync('/assets/hdr_textures/impostor_larch_nor.exr') },
    { label: 'Norway spruce A…', run: () => gltfLoader.loadAsync('/assets/models/tree_pine_v0.glb') },
    { label: 'Norway spruce B…', run: () => gltfLoader.loadAsync('/assets/models/tree_pine_v1.glb') },
    { label: 'Norway spruce C…', run: () => gltfLoader.loadAsync('/assets/models/tree_pine_v2.glb') },
    { label: 'Norway spruce LOD1…', run: () => gltfLoader.loadAsync('/assets/models/tree_pine_lod1.glb') },
    { label: 'Autumn beech/larch A…', run: () => gltfLoader.loadAsync('/assets/models/tree_larch_v0.glb') },
    { label: 'Autumn beech/larch B…', run: () => gltfLoader.loadAsync('/assets/models/tree_larch_v1.glb') },
    { label: 'Autumn beech/larch LOD1…', run: () => gltfLoader.loadAsync('/assets/models/tree_larch_lod1.glb') },
    { label: 'European oak LOD0…', run: () => gltfLoader.loadAsync('/assets/models/tree_oak_lod0.glb') },
    { label: 'European oak LOD1…', run: () => gltfLoader.loadAsync('/assets/models/tree_oak_lod1.glb') },
    { label: 'Photogrammetry ferns…', run: () => gltfLoader.loadAsync('/assets/models/fern_roadside.glb') },
    { label: 'Photogrammetry shrubs…', run: () => gltfLoader.loadAsync('/assets/models/shrub_roadside.glb') },
    { label: 'Mossy limestone boulder…', run: () => gltfLoader.loadAsync('/assets/models/rock_boulder.glb') },
    { label: 'Alpine moss rock…', run: () => gltfLoader.loadAsync('/assets/models/rock_moss.glb') },
    { label: 'Dry forest branches…', run: () => gltfLoader.loadAsync('/assets/models/dry_branch.glb') },
    { label: 'Forest bark debris…', run: () => gltfLoader.loadAsync('/assets/models/bark_debris.glb') },
    { label: 'Alpine tree stump…', run: () => gltfLoader.loadAsync('/assets/models/tree_stump.glb') },
    { label: 'Pasture fence post…', run: () => gltfLoader.loadAsync('/assets/models/fence_post.glb') },
    { label: 'Eifel overcast sky dome…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_overcast_sky_seamless.png') },
    { label: 'Eifel emerald grassland…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_grassland_tile.png') },
    { label: 'Eifel grassland normal…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_grassland_nor.png') },
    { label: 'Nordschleife slate asphalt…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nordschleife_asphalt_tile.png') },
    { label: 'Nordschleife asphalt normal…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nordschleife_asphalt_nor.png') },
    { label: 'Nordschleife asphalt rough…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nordschleife_asphalt_rough.png') },
    { label: 'Eifel autumn canopy…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_autumn_foliage_tile.png') },
    { label: 'Eifel spruce canopy…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_spruce_foliage_tile.png') },
    { label: 'Nordschleife red/white kerb…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_kerb_redwhite_tile.png') },
    { label: 'Kerb normal map…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_kerb_redwhite_nor.png') },
    { label: 'Armco galvanized guardrail…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_armco_galvanized_tile.png') },
    { label: 'Armco normal map…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_armco_galvanized_nor.png') },
    { label: 'Armco roughness map…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_armco_galvanized_rough.png') },
    { label: 'FIA catch fence alpha…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_fia_fence_alpha.png') },
    { label: 'Karussell concrete slabs…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_karussell_concrete_tile.png') },
    { label: 'Karussell normal map…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_karussell_concrete_nor.png') },
    { label: 'Karussell roughness map…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_karussell_concrete_rough.png') },
    { label: 'Track graffiti decal…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/nring_track_graffiti_alpha.png') },
    { label: 'Eifel village facade…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_house_facade_tile.png') },
    { label: 'Eifel house normal…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_house_facade_nor.png') },
    { label: 'Moselschiefer slate roof…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_slate_roof_tile.png') },
    { label: 'Slate roof normal…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_slate_roof_nor.png') },
    { label: 'Burg Nürburg basalt…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/burg_basalt_masonry_tile.png') },
    { label: 'Basalt normal…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/burg_basalt_masonry_nor.png') },
    { label: 'Basalt roughness…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/burg_basalt_masonry_rough.png') },
    { label: 'Eifel wild meadow…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_wild_meadow_tile.png') },
    { label: 'Wild meadow normal…', run: () => texLoader.loadAsync('/assets/nurburgring_tex/eifel_wild_meadow_nor.png') },
  ];

  let completed = 0;
  const results = await Promise.all(
    tasks.map(async (t) => {
      const res = await t.run();
      completed++;
      onProgress?.(Math.round((completed / tasks.length) * 100), t.label);
      return res;
    }),
  );

  const cloudy = results[0] as THREE.DataTexture;
  cloudy.mapping = THREE.EquirectangularReflectionMapping;
  const golden = results[1] as THREE.DataTexture;
  golden.mapping = THREE.EquirectangularReflectionMapping;

  const road = configureHdrTexture(results[2] as THREE.DataTexture, maxAnisotropy, true, true, false);
  const roadNor = configureHdrTexture(results[3] as THREE.DataTexture, maxAnisotropy, false, true, false);
  const roadRough = configureHdrTexture(results[4] as THREE.DataTexture, maxAnisotropy, false, true, false);

  const grass = configureHdrTexture(results[5] as THREE.DataTexture, maxAnisotropy, true);
  const grassNor = configureHdrTexture(results[6] as THREE.DataTexture, maxAnisotropy, false);
  const forestDiff = configureHdrTexture(results[7] as THREE.DataTexture, maxAnisotropy, true);
  const forestNor = configureHdrTexture(results[8] as THREE.DataTexture, maxAnisotropy, false);
  const forestRough = configureHdrTexture(results[9] as THREE.DataTexture, maxAnisotropy, false);
  const cliffDiff = configureHdrTexture(results[10] as THREE.DataTexture, maxAnisotropy, true);
  const cliffNor = configureHdrTexture(results[11] as THREE.DataTexture, maxAnisotropy, false);
  const cliffRough = configureHdrTexture(results[12] as THREE.DataTexture, maxAnisotropy, false);

  // Botanical 4-strain grass atlas & normal map (clamp vertically so tips never wrap to root!)
  const grassStrainsAtlas = configureHdrTexture(
    results[13] as THREE.DataTexture,
    maxAnisotropy,
    true,
    true,
    true,
  );
  const grassStrainsNor = configureHdrTexture(
    results[14] as THREE.DataTexture,
    maxAnisotropy,
    false,
    true,
    true,
  );

  // Octahedral tree impostor atlases (clamp edge & disable mipmap bleeding)
  const configureImpostor = (tex: THREE.DataTexture, isAlbedo: boolean) => {
    tex.colorSpace = isAlbedo ? THREE.LinearSRGBColorSpace : THREE.NoColorSpace;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    return tex;
  };
  const impostorSpruceAlbedo = configureImpostor(results[15] as THREE.DataTexture, true);
  const impostorSpruceNor = configureImpostor(results[16] as THREE.DataTexture, false);
  const impostorLarchAlbedo = configureImpostor(results[17] as THREE.DataTexture, true);
  const impostorLarchNor = configureImpostor(results[18] as THREE.DataTexture, false);

  const cfgRepeat = (tex: THREE.Texture, isSrgb: boolean, clampT = false) => {
    tex.colorSpace = isSrgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = clampT ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.anisotropy = Math.min(8, maxAnisotropy);
    tex.needsUpdate = true;
    return tex;
  };
  const eifelSky = cfgRepeat(results[36] as THREE.Texture, true, true);
  const eifelGrass = cfgRepeat(results[37] as THREE.Texture, true);
  const eifelGrassNor = cfgRepeat(results[38] as THREE.Texture, false);
  const eifelAsphalt = cfgRepeat(results[39] as THREE.Texture, true);
  const eifelAsphaltNor = cfgRepeat(results[40] as THREE.Texture, false);
  const eifelAsphaltRough = cfgRepeat(results[41] as THREE.Texture, false);
  const eifelAutumnCanopy = cfgRepeat(results[42] as THREE.Texture, true);
  const eifelSpruceCanopy = cfgRepeat(results[43] as THREE.Texture, true);
  const nringKerb = cfgRepeat(results[44] as THREE.Texture, true);
  const nringKerbNor = cfgRepeat(results[45] as THREE.Texture, false);
  const nringArmco = cfgRepeat(results[46] as THREE.Texture, true, true);
  const nringArmcoNor = cfgRepeat(results[47] as THREE.Texture, false, true);
  const nringArmcoRough = cfgRepeat(results[48] as THREE.Texture, false, true);
  const nringFenceAlpha = cfgRepeat(results[49] as THREE.Texture, true);
  const nringKarussell = cfgRepeat(results[50] as THREE.Texture, true);
  const nringKarussellNor = cfgRepeat(results[51] as THREE.Texture, false);
  const nringKarussellRough = cfgRepeat(results[52] as THREE.Texture, false);
  const nringGraffitiAlpha = cfgRepeat(results[53] as THREE.Texture, true);
  const eifelHouse = cfgRepeat(results[54] as THREE.Texture, true, true);
  const eifelHouseNor = cfgRepeat(results[55] as THREE.Texture, false, true);
  const eifelSlate = cfgRepeat(results[56] as THREE.Texture, true);
  const eifelSlateNor = cfgRepeat(results[57] as THREE.Texture, false);
  const burgBasalt = cfgRepeat(results[58] as THREE.Texture, true);
  const burgBasaltNor = cfgRepeat(results[59] as THREE.Texture, false);
  const burgBasaltRough = cfgRepeat(results[60] as THREE.Texture, false);
  const eifelWildMeadow = cfgRepeat(results[61] as THREE.Texture, true);
  const eifelWildMeadowNor = cfgRepeat(results[62] as THREE.Texture, false);

  // Deep cool blue-emerald Norway spruce matching the moody Eifel reference photo
  const pineOpts = {
    fallbackColor: 0x162f20,
    swayAmount: 0.011,
    maxAniso: maxAnisotropy,
    foliageTint: [0.36, 0.62, 0.44] as [number, number, number],
  };

  // Vibrant early-autumn amber-gold & russet-copper Eifel deciduous accents
  const larchOpts = {
    fallbackColor: 0x9b5216,
    swayAmount: 0.014,
    maxAniso: maxAnisotropy,
    foliageTint: [1.18, 0.68, 0.20] as [number, number, number],
  };

  return {
    hdri: { golden, cloudy },
    textures: {
      road,
      roadNor,
      roadRough,
      grass,
      grassNor,
      forestDiff,
      forestNor,
      forestRough,
      cliffDiff,
      cliffNor,
      cliffRough,
      grassStrainsAtlas,
      grassStrainsNor,
      impostorSpruceAlbedo,
      impostorSpruceNor,
      impostorLarchAlbedo,
      impostorLarchNor,
      eifelSky,
      eifelGrass,
      eifelGrassNor,
      eifelAsphalt,
      eifelAsphaltNor,
      eifelAsphaltRough,
      eifelAutumnCanopy,
      eifelSpruceCanopy,
      nringKerb,
      nringKerbNor,
      nringArmco,
      nringArmcoNor,
      nringArmcoRough,
      nringFenceAlpha,
      nringKarussell,
      nringKarussellNor,
      nringKarussellRough,
      nringGraffitiAlpha,
      eifelHouse,
      eifelHouseNor,
      eifelSlate,
      eifelSlateNor,
      burgBasalt,
      burgBasaltNor,
      burgBasaltRough,
      eifelWildMeadow,
      eifelWildMeadowNor,
    },
    models: {
      pineV0: extractMultiPrimitiveAsset((results[19] as { scene: THREE.Group }).scene, pineOpts),
      pineV1: extractMultiPrimitiveAsset((results[20] as { scene: THREE.Group }).scene, {
        ...pineOpts,
        swayAmount: 0.013,
        foliageTint: [0.28, 0.54, 0.38],
      }),
      pineV2: extractMultiPrimitiveAsset((results[21] as { scene: THREE.Group }).scene, {
        ...pineOpts,
        swayAmount: 0.010,
        foliageTint: [0.42, 0.68, 0.46],
      }),
      pineLod1: extractMultiPrimitiveAsset((results[22] as { scene: THREE.Group }).scene, {
        ...pineOpts,
        swayAmount: 0.008,
        foliageTint: [0.34, 0.58, 0.40],
      }),
      larchV0: extractMultiPrimitiveAsset((results[23] as { scene: THREE.Group }).scene, larchOpts),
      larchV1: extractMultiPrimitiveAsset((results[24] as { scene: THREE.Group }).scene, {
        ...larchOpts,
        foliageTint: [1.08, 0.44, 0.16],
      }),
      larchLod1: extractMultiPrimitiveAsset((results[25] as { scene: THREE.Group }).scene, {
        ...larchOpts,
        swayAmount: 0.009,
        foliageTint: [1.04, 0.58, 0.18],
      }),
      oakLod0: extractMultiPrimitiveAsset((results[26] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x355822,
        swayAmount: 0.013,
        maxAniso: maxAnisotropy,
        foliageTint: [0.56, 0.78, 0.30],
      }),
      oakLod1: extractMultiPrimitiveAsset((results[27] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x355822,
        swayAmount: 0.009,
        maxAniso: maxAnisotropy,
        foliageTint: [0.52, 0.74, 0.28],
      }),
      fern: extractMultiPrimitiveAsset((results[28] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x2f541a,
        swayAmount: 0.024,
        isGroundPlant: true,
        maxAniso: maxAnisotropy,
        foliageTint: [0.68, 0.92, 0.44],
      }),
      shrub: extractMultiPrimitiveAsset((results[29] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x2c4820,
        swayAmount: 0.015,
        maxAniso: maxAnisotropy,
        foliageTint: [0.64, 0.80, 0.44],
      }),
      rock: extractMultiPrimitiveAsset((results[30] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x767874,
        forceOpaque: true,
        roughnessMin: 0.88,
        maxAniso: maxAnisotropy,
      }),
      rockMoss: extractMultiPrimitiveAsset((results[31] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x626b60,
        forceOpaque: true,
        roughnessMin: 0.90,
        maxAniso: maxAnisotropy,
      }),
      dryBranch: extractMultiPrimitiveAsset((results[32] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x524230,
        forceOpaque: true,
        roughnessMin: 0.94,
        maxAniso: maxAnisotropy,
      }),
      barkDebris: extractMultiPrimitiveAsset((results[33] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x443628,
        forceOpaque: true,
        roughnessMin: 0.95,
        maxAniso: maxAnisotropy,
      }),
      treeStump: extractMultiPrimitiveAsset((results[34] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x544334,
        forceOpaque: true,
        roughnessMin: 0.92,
        maxAniso: maxAnisotropy,
      }),
      fencePost: extractMultiPrimitiveAsset((results[35] as { scene: THREE.Group }).scene, {
        fallbackColor: 0x584430,
        forceOpaque: true,
        roughnessMin: 0.92,
        maxAniso: maxAnisotropy,
      }),
    },
  };
}
