import * as THREE from 'three/webgpu';
import {
  atan,
  cameraPosition,
  clamp,
  context,
  dot,
  exp,
  float,
  fog,
  fract,
  Fn,
  int,
  Loop,
  max,
  metalness,
  mix,
  mrt,
  normalView,
  normalize,
  pass,
  positionWorld,
  pow,
  reflector,
  roughness,
  rtt,
  screenUV,
  sin,
  smoothstep,
  texture,
  toneMapping,
  uniform,
  vec2,
  vec3,
  vec4,
  velocity,
  velocityViewZ,
  workingToColorSpace,
} from 'three/tsl';
import { SkyMesh } from 'three/addons/objects/SkyMesh.js';
import { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import { reprojectedBeauty } from 'three/addons/tsl/display/ReprojectedBeautyNode.js';
import { oitPass } from 'three/addons/tsl/display/OITPassNode.js';
import { ssgi } from 'three/addons/tsl/display/SSGINode.js';
import { ssr } from 'three/addons/tsl/display/SSRNode.js';
import { sss } from 'three/addons/tsl/display/SSSNode.js';
import { temporalReproject } from 'three/addons/tsl/display/TemporalReprojectNode.js';
import { recurrentDenoise } from 'three/addons/tsl/display/RecurrentDenoiseNode.js';
import { godrays } from 'three/addons/tsl/display/GodraysNode.js';
import { bilateralBlur } from 'three/addons/tsl/display/BilateralBlurNode.js';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { lensflare } from 'three/addons/tsl/display/LensflareNode.js';
import { lensDirt } from 'three/addons/tsl/display/lensDirt.js';
import { taau } from 'three/addons/tsl/display/TAAUNode.js';
import { motionBlur } from 'three/addons/tsl/display/MotionBlur.js';
import { sharpen } from 'three/addons/tsl/display/SharpenNode.js';
import { dof } from 'three/addons/tsl/display/DepthOfFieldNode.js';
import { chromaticAberration } from 'three/addons/tsl/display/ChromaticAberrationNode.js';
import { film } from 'three/addons/tsl/display/FilmNode.js';
import { MeshletDrawingPipeline } from 'three/addons/pipelines/MeshletDrawingPipeline.js';
import { VisibilityBufferDrawingPipeline } from 'three/addons/pipelines/VisibilityBufferDrawingPipeline.js';
import { ready as meshletReady } from 'three/addons/utils/MeshletGeometryUtils.js';
import {
  applyCinemaColorGrade,
  createEifelOvercastCinemaLUT,
  createKodak2383AlpineLUT,
  type GradePreset,
} from './ColorGrading';
import { applyLensRaindrops } from './RainAndLensDroplets';
import { GOLDEN_SUN_OFFSET, rainIntensityUniform, sunDirUniform } from './tslShared';

export type QualityLevel = 'Ultra' | 'High' | 'Medium' | 'Low';
export type PipelineMode = 'standard' | 'meshlet' | 'visbuffer';
export type { GradePreset };

/**
 * Generates a subtle 256x256 procedural lens-dirt texture (soft bokeh dust circles
 * + gentle organic smudges, clamped to 0..0.45 so clean shots stay crystal clear).
 */
function createLensDirtTexture(): THREE.DataTexture {
  const size = 256;
  const data = new Uint8Array(size * size * 4);
  let seed = 1337;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  const acc = new Float32Array(size * size);
  for (let i = 0; i < 42; i++) {
    const cx = rand() * size;
    const cy = rand() * size;
    const rad = 5 + rand() * 19;
    const amp = 0.08 + rand() * 0.22;
    const x0 = Math.max(0, Math.floor(cx - rad));
    const x1 = Math.min(size - 1, Math.ceil(cx + rad));
    const y0 = Math.max(0, Math.floor(cy - rad));
    const y1 = Math.min(size - 1, Math.ceil(cy + rad));
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const d = Math.hypot(x - cx, y - cy) / rad;
        if (d < 1.0) {
          const ring = (1.0 - d * d) * (0.65 + 0.35 * Math.sin(d * Math.PI));
          acc[y * size + x] += ring * amp;
        }
      }
    }
  }

  for (let i = 0; i < size * size; i++) {
    const v = Math.min(0.45, acc[i]);
    const byte = Math.round(v * 255);
    data[i * 4] = byte;
    data[i * 4 + 1] = Math.round(byte * 0.94);
    data[i * 4 + 2] = Math.round(byte * 0.86);
    data[i * 4 + 3] = 255;
  }

  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Pure TSL 14-step jittered screen-space crepuscular Golden Hour sunbeams slicing
 * through gaps in the Alpine spruce canopy from the low-angle sun!
 */
function createSunbeamsNode(
  depthTex: ReturnType<ReturnType<typeof pass>['getTextureNode']>,
  sunScreenPos: THREE.Node<'vec2'>,
  sunVisible: THREE.Node<'float'>,
) {
  return Fn(() => {
    const startUV = screenUV;
    const toSun = sunScreenPos.sub(startUV);
    const stepCount = 14;
    const stepDelta = toSun.mul(0.72 / stepCount);

    const jitter = fract(sin(dot(startUV, vec2(12.9898, 78.233))).mul(43758.5453));
    const samplePos = vec2(startUV.add(stepDelta.mul(jitter))).toVar();
    const illum = float(0.0).toVar();
    const decay = float(1.0).toVar();

    Loop(stepCount, () => {
      const sUV = clamp(samplePos, vec2(0.002), vec2(0.998));
      const d = depthTex.sample(sUV).r;
      const isSky = d.greaterThan(0.996).select(float(1.0), float(0.0));
      illum.addAssign(isSky.mul(decay));
      decay.mulAssign(0.89);
      samplePos.addAssign(stepDelta);
    });

    const radialFade = clamp(float(1.0).sub(toSun.length().mul(0.72)), float(0.0), float(1.0));
    const rayIntensity = illum.div(stepCount).mul(pow(radialFade, float(1.65))).mul(sunVisible);
    return vec3(1.38, 0.78, 0.28).mul(rayIntensity).mul(0.16);
  })();
}

/**
 * Exclusive Golden Hour rendering pipeline built 100% on modern Three.js r188:
 *  - `WebGPURenderer` with automatic WebGL2 fallback
 *  - Physical `SkyMesh` tuned for low ~19° Golden Hour sun + volumetric clouds
 *  - 2K Golden Hour HDRI IBL (`alps_golden_2k.hdr` via `HDRLoader` + `PMREMGenerator`)
 *  - Pure TSL directional Mie height fog (`scene.fogNode`)
 *  - MRT pre-pass (`normalView`, `velocity`, `depth`) -> `ReprojectedBeautyNode`
 *  - `SSGINode` multi-bounce global illumination + AO + `SSSNode` contact shadows
 *  - 3-Cascade `CSMShadowNode` (2048²)
 *  - Crepuscular sunbeams + `BloomNode` + `LensflareNode`
 *  - `TRAANode` temporal AA + `DepthOfFieldNode` + dynamic canopy auto-exposure + `AgXToneMapping`
 *  - FidelityFX RCAS `SharpenNode` + `ChromaticAberrationNode` + Kodak 2383 3D LUT / ASC CDL + `FilmNode`
 */
export class SkyAndLighting {
  public readonly renderer: THREE.WebGPURenderer;
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly sunLight: THREE.DirectionalLight;
  public readonly godraysSunLight: THREE.DirectionalLight;
  public readonly hemiLight: THREE.HemisphereLight;
  public readonly sky: SkyMesh;
  public readonly roadReflector: ReturnType<typeof reflector>;
  public backendName: 'WebGPU' | 'WebGL2' = 'WebGL2';
  public pipelineMode: PipelineMode = 'standard';

  private readonly goldenHdri: THREE.DataTexture;
  private readonly overcastDome: THREE.Mesh;
  private readonly sunbeamStrengthUniform = uniform(0.0);
  private readonly lensDirtTex = createLensDirtTexture();
  private quality: QualityLevel = 'High';
  private grade: GradePreset = 'Eifel Film';
  private renderPipeline: THREE.RenderPipeline | null = null;
  private csm: CSMShadowNode | null = null;
  private readonly sunOffset = GOLDEN_SUN_OFFSET.clone();
  private readonly sunTargetPos = new THREE.Vector3();
  private readonly sunWorldScratch = new THREE.Vector3();
  private readonly sunScreenUniform = uniform(new THREE.Vector2(0.18, 0.68));
  private readonly sunVisibleUniform = uniform(0.65);
  private readonly fogDensityUniform = uniform(0.00030);
  private readonly exposureUniform = uniform(0.96);
  private readonly motionBlurStrengthUniform = uniform(0.0);
  private readonly eifelLutTexture = createEifelOvercastCinemaLUT(32);
  private readonly kodakLutTexture = createKodak2383AlpineLUT(32);
  private readonly lutIntensityUniform = uniform(0.92);
  private readonly lutSelectUniform = uniform(0.0); // 0 = Eifel Film, 1 = Kodak 2383
  private readonly dofFocusUniform = uniform(32.0);
  private readonly dofFocalLengthUniform = uniform(420.0);
  private readonly dofBokehUniform = uniform(0.28);
  private readonly caStrengthUniform = uniform(0.05);
  private readonly filmIntensityUniform = uniform(0.020);
  private currentExposure = 0.96;

  // Retained TSL pass nodes built ONCE so quality switches never leak render targets or reset TAAU history
  private prePassRef: ReturnType<typeof pass> | null = null;
  private scenePass: ReturnType<typeof oitPass> | null = null;
  private prePassDepthNode: THREE.Node<'float'> | null = null;
  private ssgiPass: ReturnType<typeof ssgi> | null = null;
  private ssrPass: ReturnType<typeof ssr> | null = null;
  private sssPass: ReturnType<typeof sss> | null = null;
  private highQualityContext: ReturnType<typeof context> | null = null;
  private highQualityOutput: THREE.Node<'vec4'> | null = null;
  private lowQualityOutput: THREE.Node<'vec4'> | null = null;

  constructor(
    canvas: HTMLCanvasElement,
    goldenHdri: THREE.DataTexture,
    overcastSkyTex: THREE.Texture | null = null,
  ) {
    this.goldenHdri = goldenHdri;

    this.renderer = new THREE.WebGPURenderer({
      canvas,
      antialias: false,
      powerPreference: 'high-performance',
      reversedDepthBuffer: false,
    });
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.AgXToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.renderer.info.autoReset = false;

    this.scene = new THREE.Scene();

    // Rich deep blue-slate Eifel mountain aerial perspective mist (zero foreground washout!)
    const viewVec = positionWorld.sub(cameraPosition);
    const dist = viewVec.length();
    const viewDir = viewVec.div(dist.max(0.001));
    const horizonBand = smoothstep(float(-0.02), float(0.28), viewDir.y);
    const fogColor = mix(vec3(0.26, 0.33, 0.41), vec3(0.18, 0.25, 0.35), horizonBand);
    const heightAtten = exp(
      max(float(0.0), positionWorld.y.sub(cameraPosition.y).sub(30.0)).mul(-0.0065),
    );
    const fogFactor = clamp(
      float(1.0).sub(
        exp(dist.negate().mul(this.fogDensityUniform).mul(mix(float(0.45), float(1.0), heightAtten))),
      ),
      float(0.0),
      float(0.62),
    );
    this.scene.fogNode = fog(fogColor, fogFactor);

    this.camera = new THREE.PerspectiveCamera(
      56,
      window.innerWidth / window.innerHeight,
      0.25,
      8500,
    );

    // Physical r188 SkyMesh kept disabled behind the moody overcast Eifel sky dome
    this.sky = new SkyMesh();
    this.sky.scale.setScalar(16000);
    this.sky.rayleigh.value = 2.65;
    this.sky.mieCoefficient.value = 0.0095;
    this.sky.mieDirectionalG.value = 0.86;
    this.sky.cloudCoverage.value = 0.0;
    this.sky.cloudDensity.value = 0.0;
    this.sky.showSunDisc.value = 0;
    this.sky.sunPosition.value.copy(sunDirUniform.value).multiplyScalar(4000);
    this.sky.visible = false;
    this.scene.add(this.sky);

    // Panoramic Overcast Autumn Eifel Sky Dome (matches brooding slate-silver storm clouds!)
    const domeGeo = new THREE.SphereGeometry(7200, 48, 24);
    const domeMat = new THREE.MeshBasicNodeMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
    });
    if (overcastSkyTex) {
      const sDir = normalize(positionWorld.sub(cameraPosition));
      const skyU = atan(sDir.z, sDir.x).div(Math.PI * 2).add(0.5);
      const skyV = clamp(float(1.0).sub(sDir.y.max(0.0).pow(0.75)), float(0.02), float(0.98));
      domeMat.colorNode = pow(
        texture(overcastSkyTex, vec2(skyU, skyV)).rgb,
        vec3(1.18),
      ).mul(vec3(1.08, 1.12, 1.18));
    } else {
      domeMat.colorNode = vec3(0.46, 0.50, 0.55);
    }
    this.overcastDome = new THREE.Mesh(domeGeo, domeMat);
    this.overcastDome.name = 'eifel_overcast_sky_dome';
    this.overcastDome.frustumCulled = false;
    this.scene.add(this.overcastDome);

    // Crisp overcast depth: darker deep-forest shadow bounce prevents milky gray washout!
    this.hemiLight = new THREE.HemisphereLight(0x8aa8c8, 0x0c180a, 0.46);
    this.scene.add(this.hemiLight);

    // Stronger diffused overcast cool-silver key light for crisp tree/kerb/banking modeling
    this.sunLight = new THREE.DirectionalLight(0xeaf2ff, 3.6);
    this.sunLight.position.copy(this.sunOffset);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(2048, 2048);
    this.sunLight.shadow.camera.near = 10;
    this.sunLight.shadow.camera.far = 380;
    this.sunLight.shadow.bias = -0.00035;
    this.sunLight.shadow.normalBias = 0.045;

    this.csm = new CSMShadowNode(this.sunLight, {
      cascades: 3,
      maxFar: 240,
      mode: 'practical',
      lightMargin: 110,
    });
    this.csm.fade = false;
    this.sunLight.shadow.shadowNode = this.csm;

    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    // Dedicated lightweight non-CSM directional shadow light strictly for 3D shadow-marched GodraysNode
    this.godraysSunLight = new THREE.DirectionalLight(0xffb45c, 0.001);
    this.godraysSunLight.position.copy(this.sunOffset);
    this.godraysSunLight.castShadow = true;
    this.godraysSunLight.shadow.mapSize.set(512, 512);
    this.godraysSunLight.shadow.camera.left = -80;
    this.godraysSunLight.shadow.camera.right = 80;
    this.godraysSunLight.shadow.camera.top = 80;
    this.godraysSunLight.shadow.camera.bottom = -80;
    this.godraysSunLight.shadow.camera.near = 10;
    this.godraysSunLight.shadow.camera.far = 260;
    this.godraysSunLight.shadow.bias = -0.0008;
    this.scene.add(this.godraysSunLight);
    this.scene.add(this.godraysSunLight.target);

    // Feature #3: True Planar Mirror Reflector oriented flat on the XZ road plane beneath the BMW M4!
    this.roadReflector = reflector({
      resolutionScale: 0.35,
      bounces: false,
      generateMipmaps: true,
    });
    this.roadReflector.target.rotation.x = -Math.PI * 0.5;
    this.roadReflector.target.name = 'wet_road_planar_reflector_target';
    this.scene.add(this.roadReflector.target);
  }

  public getPrePassDepth(): THREE.Node<'float'> | null {
    return this.prePassDepthNode;
  }

  public async setDrawingPipelineMode(mode: PipelineMode): Promise<PipelineMode> {
    if (this.backendName !== 'WebGPU') {
      this.pipelineMode = 'standard';
      return this.pipelineMode;
    }
    try {
      if (mode === 'meshlet') {
        await meshletReady;
        this.renderer.drawingPipeline = new MeshletDrawingPipeline();
        this.pipelineMode = 'meshlet';
      } else if (mode === 'visbuffer') {
        await meshletReady;
        this.renderer.drawingPipeline = new VisibilityBufferDrawingPipeline();
        this.pipelineMode = 'visbuffer';
      } else {
        this.pipelineMode = 'standard';
      }
      console.info('[SkyAndLighting] Active drawing pipeline:', this.pipelineMode);
    } catch (err) {
      console.warn('[SkyAndLighting] Drawing pipeline fallback to standard:', err);
      this.pipelineMode = 'standard';
    }
    return this.pipelineMode;
  }

  public async init(): Promise<void> {
    await this.renderer.init();

    const backend = this.renderer.backend as { isWebGPUBackend?: boolean } | null;
    this.backendName = backend?.isWebGPUBackend ? 'WebGPU' : 'WebGL2';

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromEquirectangular(this.goldenHdri).texture;
    this.scene.environmentRotation.set(0, 0.45, 0);
    // Strong overcast sky HDRI reflection gives wet asphalt, leaves & Armco mirror-like gleam!
    this.scene.environmentIntensity = 1.38;
    pmrem.dispose();

    // Prime shadow map once so godraysSunLight.shadow.map.depthTexture is allocated before GodraysNode.setup()
    this.renderer.render(this.scene, this.camera);

    this.buildRenderPipeline();
  }

  private buildRenderPipeline(): void {
    const pipeline = new THREE.RenderPipeline(this.renderer);
    pipeline.outputColorTransform = false;

    // Pre-pass MRT emitting normals + motion vectors + metalness/roughness for SSGI, SSR & TAAU!
    const prePass = pass(this.scene, this.camera);
    prePass.transparent = false;
    prePass.setMRT(
      mrt({
        output: normalView,
        velocity: vec3(velocity, velocityViewZ),
        metalrough: vec2(metalness, roughness),
      }),
    );

    const prePassNormal = prePass.getTextureNode();
    const prePassDepth = prePass.getTextureNode('depth');
    const prePassVelocity = prePass.getTextureNode('velocity');
    const prePassMetalRough = prePass.getTextureNode('metalrough');
    const prePassViewZ = prePass.getViewZNode();
    this.prePassRef = prePass;
    this.prePassDepthNode = prePassDepth.r;

    // Feature #14: Order-Independent Transparency (`OITPassNode`) for layered tire spray, rain & mist!
    const scenePass = oitPass(this.scene, this.camera);
    const oitBeauty = rtt(scenePass as unknown as THREE.Node<'vec4'>);

    // Multi-bounce Screen-Space Global Illumination + 2nd-gen Stochastic GGX SSR -> TemporalReproject -> RecurrentDenoise!
    const prevBeauty = rtt(reprojectedBeauty(scenePass, prePass));
    const ssgiPass = ssgi(prevBeauty, prePassDepth, prePassNormal, this.camera);
    ssgiPass.resolutionScale = 0.5;
    ssgiPass.useTemporalFiltering = true;
    ssgiPass.sliceCount.value = 2;
    ssgiPass.stepCount.value = 8;
    ssgiPass.aoIntensity.value = 1.85;
    ssgiPass.giIntensity.value = 1.40;
    ssgiPass.radius.value = 6.5;
    ssgiPass.thickness.value = 1.2;

    let ssrPass: ReturnType<typeof ssr>;
    let indirectSpecularNode: THREE.Node<'vec4'>;
    try {
      ssrPass = ssr(prevBeauty, prePassDepth, prePassNormal as unknown as THREE.Node<'vec3'>, {
        camera: this.camera,
        metalnessNode: prePassMetalRough.r,
        roughnessNode: prePassMetalRough.g,
        reflectNonMetals: true,
        stochastic: true,
        binaryRefine: true,
      });
      ssrPass.resolutionScale = 0.65;
      ssrPass.maxDistance.value = 95;
      ssrPass.thickness.value = 0.45;
      ssrPass.intensity.value = 1.65;

      const hitDist = ssrPass.getHitDistanceNode();
      const reprojSSR = temporalReproject(
        ssrPass.getTextureNode(),
        prePassDepth,
        prePassNormal,
        prePassVelocity,
        this.camera,
        hitDist ? { hitDistance: hitDist } : undefined,
      );
      const denoisedSSR = recurrentDenoise(reprojSSR, this.camera, {
        depth: prePassDepth,
        normal: prePassNormal as unknown as THREE.Node<'vec3'>,
        metalRoughness: prePassMetalRough,
        raw: ssrPass.getTextureNode(),
        hitDistance: hitDist ?? null,
        mode: 'specular',
        accumulate: true,
      });
      indirectSpecularNode = denoisedSSR.getTextureNode().sample(screenUV);
    } catch (err) {
      console.warn('[SkyAndLighting] Stochastic SSR + RecurrentDenoise fallback to classic SSR:', err);
      ssrPass = ssr(prevBeauty, prePassDepth, prePassNormal as unknown as THREE.Node<'vec3'>, {
        camera: this.camera,
        metalnessNode: prePassMetalRough.r,
        roughnessNode: prePassMetalRough.g,
        reflectNonMetals: true,
        stochastic: false,
        binaryRefine: true,
      });
      ssrPass.resolutionScale = 0.70;
      ssrPass.maxDistance.value = 90;
      ssrPass.thickness.value = 0.42;
      ssrPass.intensity.value = 1.55;
      indirectSpecularNode = ssrPass.getTextureNode().sample(screenUV);
    }

    // Razor-sharp Screen-Space Contact Shadows grounding every grass clump, guardrail & curb
    const sssPass = sss(prePassDepth, this.camera, this.sunLight);
    sssPass.resolutionScale = 0.6;
    sssPass.maxDistance.value = 0.24;
    sssPass.thickness.value = 0.035;
    sssPass.shadowIntensity.value = 0.92;
    sssPass.quality.value = 0.65;

    this.scenePass = scenePass;
    this.ssgiPass = ssgiPass;
    this.ssrPass = ssrPass;
    this.sssPass = sssPass;

    // True 3D shadow-marched volumetric Godrays + bilateral edge-preserving blur (physical ADDITIVE scatter!)
    const godraysPass = godrays(prePassDepth, this.camera, this.godraysSunLight);
    godraysPass.resolutionScale = 0.5;
    godraysPass.raymarchSteps.value = 40;
    godraysPass.density.value = 0.18;
    godraysPass.maxDensity.value = 0.14;
    godraysPass.distanceAttenuation.value = 2.1;
    const godraysBlur = bilateralBlur(godraysPass.getTextureNode(), undefined, 3, 0.12);

    // Clamped subtle bloom + gated godrays/flare (0 in overcast Eifel so distant hills stay crisp!)
    const sceneTex = oitBeauty;
    const godrayScatter = vec3(0.92, 0.96, 1.0)
      .mul(godraysBlur.getTextureNode().r)
      .mul(this.sunbeamStrengthUniform.mul(0.22));
    const sceneWithGodrays = sceneTex.add(vec4(godrayScatter, float(0.0)));

    const clampedForBloom = vec4(sceneTex.rgb.min(vec3(10.0)), float(1.0));
    const bloomPass = bloom(clampedForBloom, 0.045, 0.28, 1.85);
    const flarePass = lensflare(bloomPass, {
      ghostTint: vec3(1.0, 0.85, 0.65),
      threshold: float(0.85),
      ghostSamples: float(3),
      ghostSpacing: float(0.28),
      ghostAttenuationFactor: float(26.0),
    });
    // Wet storm dynamically boosts lensDirt wet-glass glare!
    const dirtPass = lensDirt(
      bloomPass,
      texture(this.lensDirtTex),
      float(0.08).add(rainIntensityUniform.mul(0.28)),
    );

    const ssgiAO = ssgiPass.getAONode();
    const ssgiGI = ssgiPass.getGINode();
    const sssTex = sssPass.getTextureNode();
    this.highQualityContext = context(null as unknown as THREE.Node, {
      ao: ssgiAO.sample(screenUV).r,
      indirectDiffuse: vec4(ssgiGI.sample(screenUV).rgb, float(0.32)),
      indirectSpecular: indirectSpecularNode,
      shadow: sssTex.sample(screenUV).r,
      shadowLight: this.sunLight,
    });

    const rays = createSunbeamsNode(
      prePassDepth,
      this.sunScreenUniform,
      this.sunVisibleUniform,
    ).mul(this.sunbeamStrengthUniform);
    const hdr = sceneWithGodrays
      .add(vec4(rays, float(0.0)))
      .add(bloomPass)
      .add(vec4(flarePass.getTextureNode()).mul(this.sunbeamStrengthUniform.mul(0.10)))
      .add(vec4(dirtPass.rgb, float(0.0)));

    // Feature #11b: Screen-space refractive camera-lens / windshield raindrops!
    const hdrRtt = rtt(hdr);
    const hdrWithDrops = rtt(applyLensRaindrops(hdrRtt, rainIntensityUniform));

    // Feature #15b: TAAUNode 9-tap Lanczos2 Temporal Anti-Aliasing Upscaling!
    const aaHdr = taau(hdrWithDrops, prePassDepth, prePassVelocity, this.camera);
    const dofHdr = dof(
      aaHdr,
      prePassViewZ,
      this.dofFocusUniform,
      this.dofFocalLengthUniform,
      this.dofBokehUniform,
    );
    const dofTex = rtt(dofHdr);
    const blurredHdr = motionBlur(
      dofTex,
      prePassVelocity.xy.mul(this.motionBlurStrengthUniform),
      int(8),
    );
    const mappedLinear = toneMapping(THREE.AgXToneMapping, this.exposureUniform, blurredHdr);
    const srgbOut = workingToColorSpace(mappedLinear, THREE.SRGBColorSpace);
    const sharpOut = sharpen(vec4(srgbOut.rgb, float(1.0)), float(0.18), false);
    const caOut = chromaticAberration(
      sharpOut,
      this.caStrengthUniform,
      vec2(0.5, 0.5),
      float(1.0),
    ) as unknown as THREE.Node<'vec4'>;
    const eifelGraded = applyCinemaColorGrade(caOut, this.eifelLutTexture, this.lutIntensityUniform);
    const kodakGraded = applyCinemaColorGrade(caOut, this.kodakLutTexture, this.lutIntensityUniform);
    const gradedOut = mix(eifelGraded, kodakGraded, this.lutSelectUniform);
    this.highQualityOutput = film(
      gradedOut,
      this.filmIntensityUniform,
    ) as unknown as THREE.Node<'vec4'>;

    // Medium/Low lightweight chain
    const lowMapped = toneMapping(THREE.AgXToneMapping, this.exposureUniform, sceneTex);
    const lowSrgb = workingToColorSpace(lowMapped, THREE.SRGBColorSpace);
    this.lowQualityOutput = mix(
      applyCinemaColorGrade(vec4(lowSrgb.rgb, float(1.0)), this.eifelLutTexture, this.lutIntensityUniform),
      applyCinemaColorGrade(vec4(lowSrgb.rgb, float(1.0)), this.kodakLutTexture, this.lutIntensityUniform),
      this.lutSelectUniform,
    );

    this.renderPipeline = pipeline;
    this.setQuality(this.quality);
  }

  public setQuality(level: QualityLevel): void {
    this.quality = level;

    if (level === 'Ultra') {
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      this.renderer.shadowMap.enabled = true;
      this.sunLight.castShadow = true;
      this.sunLight.shadow.mapSize.set(2048, 2048);
      this.fogDensityUniform.value = 0.00030;
      this.dofBokehUniform.value = 0.16;
      this.caStrengthUniform.value = 0.025;
      this.filmIntensityUniform.value = 0.018;
      if (this.prePassRef && this.scenePass) {
        this.prePassRef.setResolutionScale(1.0);
        this.scenePass.setResolutionScale(1.0);
      }
      if (this.ssgiPass) {
        this.ssgiPass.resolutionScale = 0.65;
        this.ssgiPass.sliceCount.value = 3;
        this.ssgiPass.stepCount.value = 12;
        this.ssgiPass.giIntensity.value = 1.45;
      }
      if (this.ssrPass) {
        this.ssrPass.resolutionScale = 0.85;
      }
      if (this.sssPass) {
        this.sssPass.resolutionScale = 0.65;
        this.sssPass.shadowIntensity.value = 0.94;
      }
    } else if (level === 'High') {
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
      this.renderer.shadowMap.enabled = true;
      this.sunLight.castShadow = true;
      this.sunLight.shadow.mapSize.set(2048, 2048);
      this.fogDensityUniform.value = 0.00032;
      this.dofBokehUniform.value = 0.12;
      this.caStrengthUniform.value = 0.02;
      this.filmIntensityUniform.value = 0.018;
      if (this.prePassRef && this.scenePass) {
        this.prePassRef.setResolutionScale(0.90);
        this.scenePass.setResolutionScale(0.90);
      }
      if (this.ssgiPass) {
        this.ssgiPass.resolutionScale = 0.5;
        this.ssgiPass.sliceCount.value = 2;
        this.ssgiPass.stepCount.value = 8;
        this.ssgiPass.giIntensity.value = 1.40;
      }
      if (this.ssrPass) {
        this.ssrPass.resolutionScale = 0.70;
      }
      if (this.sssPass) {
        this.sssPass.resolutionScale = 0.6;
        this.sssPass.shadowIntensity.value = 0.92;
      }
    } else if (level === 'Medium') {
      this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
      this.renderer.shadowMap.enabled = true;
      this.sunLight.castShadow = true;
      this.sunLight.shadow.mapSize.set(1024, 1024);
      this.fogDensityUniform.value = 0.00038;
    } else {
      this.renderer.setPixelRatio(1);
      this.renderer.shadowMap.enabled = false;
      this.sunLight.castShadow = false;
      this.fogDensityUniform.value = 0.00032;
    }

    if (this.renderPipeline && this.scenePass) {
      if ((level === 'Ultra' || level === 'High') && this.highQualityOutput && this.highQualityContext) {
        this.scenePass.contextNode = this.highQualityContext;
        this.renderPipeline.outputNode = this.highQualityOutput;
      } else if (this.lowQualityOutput) {
        this.scenePass.contextNode = null;
        this.renderPipeline.outputNode = this.lowQualityOutput;
      }
      this.renderPipeline.needsUpdate = true;
    }

    this.resize();
  }

  public setGrade(preset: GradePreset): void {
    this.grade = preset;
    if (preset === 'Eifel Film') {
      this.lutSelectUniform.value = 0.0;
      this.lutIntensityUniform.value = 0.92;
    } else if (preset === 'Kodak 2383') {
      this.lutSelectUniform.value = 1.0;
      this.lutIntensityUniform.value = 0.82;
    } else {
      this.lutIntensityUniform.value = 0.0;
    }
  }

  public getGrade(): GradePreset {
    return this.grade;
  }

  public getQuality(): QualityLevel {
    return this.quality;
  }

  public update(
    playerPos: THREE.Vector3,
    biome: number,
    speedMps = 0,
    forwardDir?: { x: number; y: number; z: number },
  ): void {
    const snap = 2;
    const fx = forwardDir ? forwardDir.x : 0;
    const fz = forwardDir ? forwardDir.z : -1;
    this.sunTargetPos.set(
      Math.round((playerPos.x + fx * 26) / snap) * snap,
      Math.round(playerPos.y / snap) * snap,
      Math.round((playerPos.z + fz * 26) / snap) * snap,
    );
    this.sunLight.target.position.copy(this.sunTargetPos);
    this.sunLight.position.copy(this.sunTargetPos).add(this.sunOffset);
    this.godraysSunLight.target.position.copy(this.sunTargetPos);
    this.godraysSunLight.position.copy(this.sunTargetPos).add(this.sunOffset);

    // Zero motion blur on static captures or slow speeds so frames are razor sharp
    this.motionBlurStrengthUniform.value =
      speedMps <= 1 ? 0.0 : Math.min(0.32, Math.max(0, (speedMps - 14) / 55) * 0.32);

    // Keep overcast dome centered cleanly on the camera
    this.overcastDome.position.copy(this.camera.position);

    // Keep planar mirror reflector aligned to the active wet asphalt plane beneath the BMW M4
    this.roadReflector.target.position.set(playerPos.x, playerPos.y + 0.03, playerPos.z);

    // Balanced exposure for deep shadows & gleaming wet mirror highlights under Eifel Film LUT
    const targetExp = 0.96 + biome * 0.02;
    this.currentExposure += (targetExp - this.currentExposure) * 0.12;
    this.exposureUniform.value = this.currentExposure;
    this.renderer.toneMappingExposure = this.currentExposure;

    // Project low sun direction into screen UV space for crepuscular sunbeams
    this.sunWorldScratch.copy(this.camera.position).addScaledVector(sunDirUniform.value, 2000);
    this.sunWorldScratch.project(this.camera);
    const inFront = this.sunWorldScratch.z < 1.0 ? 1 : 0;
    const sx = this.sunWorldScratch.x * 0.5 + 0.5;
    const sy = this.sunWorldScratch.y * 0.5 + 0.5;
    this.sunScreenUniform.value.set(sx, sy);

    const edgeDist = Math.max(Math.abs(sx - 0.5) - 0.5, Math.abs(sy - 0.5) - 0.5, 0);
    this.sunVisibleUniform.value = inFront * Math.max(0, 1.0 - edgeDist * 1.4);
  }

  public render(): void {
    this.renderer.info.reset();
    if (this.renderPipeline) {
      this.renderPipeline.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
  }

  public resize(): void {
    const w = window.innerWidth;
    const h = window.innerHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }
}
