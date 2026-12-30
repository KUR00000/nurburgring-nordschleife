import * as THREE from 'three/webgpu';
import {
  clamp,
  dot,
  float,
  fract,
  mix,
  normalLocal,
  normalize,
  positionLocal,
  pow,
  sin,
  smoothstep,
  uniform,
  uv,
  vec3,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { TileShadowNode } from 'three/addons/tsl/shadows/TileShadowNode.js';
import type { VehicleSlot } from './VehicleSlot';
import { vehicleBrakeUniform, windTime } from './tslShared';

interface WheelRig {
  spinPivot: THREE.Group;
  steerPivot?: THREE.Group;
  radius: number;
}

const WHEEL_RADIUS = 0.335;

/**
 * Loads and upgrades the user's real BMW M4 Red-Eyes GLB (`/assets/models/bmw_m4_redeyes_v3.glb`)
 * inside `VehicleSlot` with full Three.js r188 WebGPU/TSL photorealism upgrades:
 *  - Feature #13a: Dual-layer metallic-flake clearcoat paint (`clearcoat: 1.0`, procedural micro-flake shimmer)
 *  - Feature #13b: Thin-film iridescent carbon fiber (`iridescence: 0.42`, `iridescenceIOR: 1.45`)
 *  - Feature #13c: Chromatic glass dispersion (`dispersion: 0.45`, `ior: 1.52`)
 *  - Feature #12a: Incandescent carbon-ceramic brake discs + wheel-arch glow `PointLight`s
 *  - Feature #12b: Iconic BMW Red-Eyes crimson DRLs + dynamic brake taillights (`vehicleBrakeUniform`)
 *  - Feature #12c: Quad exhaust off-throttle backfire pop flames + animated heat-haze shimmer plumes
 *  - Feature #4a: Dual forward LED `SpotLight` headlights (with `TileShadowNode` on WebGPU backend)
 */
export class HeroGT3Car {
  public readonly vehicleSlot: VehicleSlot;
  public readonly modelRoot = new THREE.Group();
  public brakeTemp = 0.0;

  private readonly brakeTempUniform = uniform(0.0);
  private readonly backfireUniform = uniform(0.0);
  private readonly heatUniform = uniform(0.25);
  private readonly wheelRigs: WheelRig[] = [];
  private readonly brakeLights: THREE.PointLight[] = [];
  private readonly headlights: THREE.SpotLight[] = [];
  private readonly backfireMeshes: THREE.Mesh[] = [];
  private readonly heatMeshes: THREE.Mesh[] = [];
  private readonly backfireMat: THREE.MeshBasicNodeMaterial;
  private readonly heatMat: THREE.MeshBasicNodeMaterial;
  private wheelSpinAngle = 0;
  private backfirePulse = 0;
  private isLoaded = false;

  constructor(vehicleSlot: VehicleSlot) {
    this.vehicleSlot = vehicleSlot;
    this.modelRoot.name = 'bmw_m4_redeyes_hero';
    // BMW GLB faces +Z with bottom at Y=-0.002; rotate π so nose points -Z forward down the track!
    this.modelRoot.rotation.y = Math.PI;
    this.modelRoot.position.y = 0.002;
    this.vehicleSlot.bodyAnchor.add(this.modelRoot);

    // Exhaust backfire pop flame cones (4x quad BMW M4 tips in VehicleSlot space, rear = +Z)
    const flameGeo = new THREE.ConeGeometry(0.075, 0.56, 10, 1, true);
    flameGeo.rotateX(Math.PI * 0.5);
    flameGeo.translate(0, 0, 0.28);
    this.backfireMat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    const fUv = uv();
    const fCore = pow(float(1.0).sub(fUv.y), float(1.7));
    const fCol = mix(vec3(3.8, 0.85, 0.12), vec3(0.45, 0.88, 3.6), smoothstep(float(0.55), float(0.95), float(1.0).sub(fUv.y)));
    this.backfireMat.colorNode = fCol.mul(this.backfireUniform.mul(2.4));
    this.backfireMat.opacityNode = fCore.mul(this.backfireUniform).clamp(0.0, 0.95);

    // Rising heat-haze turbulence shimmer quads behind quad exhaust tips
    const heatGeo = new THREE.PlaneGeometry(0.36, 0.62, 1, 6);
    heatGeo.translate(0, 0.28, 0);
    this.heatMat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.DoubleSide,
    });
    const hUv = uv();
    const waveA = sin(hUv.y.mul(26.0).sub(windTime.mul(22.0)).add(hUv.x.mul(10.0))).mul(0.5).add(0.5);
    const waveB = sin(hUv.y.mul(41.0).sub(windTime.mul(31.0)).sub(hUv.x.mul(14.0))).mul(0.5).add(0.5);
    const plumeEdge = smoothstep(float(0.0), float(0.35), hUv.x)
      .mul(float(1.0).sub(smoothstep(float(0.65), float(1.0), hUv.x)))
      .mul(smoothstep(float(0.0), float(0.2), hUv.y))
      .mul(float(1.0).sub(smoothstep(float(0.45), float(1.0), hUv.y)));
    const heatAlpha = plumeEdge.mul(waveA.mul(0.6).add(waveB.mul(0.4))).mul(this.heatUniform).mul(0.16);
    this.heatMat.colorNode = vec3(0.94, 0.96, 1.0).mul(float(0.9).add(waveA.mul(0.2)));
    this.heatMat.opacityNode = heatAlpha;

    const tipX = [-0.50, -0.35, 0.35, 0.50];
    for (const x of tipX) {
      const f = new THREE.Mesh(flameGeo, this.backfireMat);
      f.position.set(x, 0.25, 2.34);
      f.visible = false;
      this.vehicleSlot.bodyAnchor.add(f);
      this.backfireMeshes.push(f);

      const h = new THREE.Mesh(heatGeo, this.heatMat);
      h.position.set(x, 0.26, 2.52);
      this.vehicleSlot.bodyAnchor.add(h);
      this.heatMeshes.push(h);
    }

    // Wheel-arch incandescent brake glow point lights (front & rear axles)
    const frontBrakeLight = new THREE.PointLight(0xff5212, 0.0, 3.2, 2.0);
    frontBrakeLight.position.set(0, 0.34, -1.52);
    const rearBrakeLight = new THREE.PointLight(0xff420e, 0.0, 2.8, 2.0);
    rearBrakeLight.position.set(0, 0.34, 1.32);
    this.vehicleSlot.bodyAnchor.add(frontBrakeLight, rearBrakeLight);
    this.brakeLights.push(frontBrakeLight, rearBrakeLight);

    // Dual forward LED projector headlights pointing straight down -Z
    for (const side of [-0.68, 0.68]) {
      const spot = new THREE.SpotLight(0xeef4ff, 18.0, 95.0, Math.PI * 0.19, 0.48, 1.5);
      spot.position.set(side, 0.60, -2.26);
      spot.target.position.set(side * 0.9, 0.12, -26.0);
      spot.castShadow = false;
      this.vehicleSlot.bodyAnchor.add(spot, spot.target);
      this.headlights.push(spot);
    }
  }

  public async load(
    isWebGPU: boolean,
    onProgress?: (pct: number) => void,
  ): Promise<void> {
    const loader = new GLTFLoader();
    const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
      loader.load(
        '/assets/models/bmw_m4_redeyes_opt.glb',
        (res) => resolve(res),
        (evt) => {
          if (evt.total > 0 && onProgress) {
            onProgress(Math.min(100, Math.round((evt.loaded / evt.total) * 100)));
          }
        },
        (err) => reject(err),
      );
    });

    const carScene = gltf.scene;
    carScene.updateMatrixWorld(true);

    // Upgrade & deduplicate BMW M4 materials into reusable role-based TSL shaders (73 -> ~18 shaders!)
    const roleMatPool = new Map<string, THREE.Material>();
    const matCache = new Map<THREE.Material, THREE.Material>();
    let uniqueCompiled = 0;

    carScene.traverse((child) => {
      const mesh = child as THREE.Mesh;
      if (!mesh.isMesh) return;

      const srcMats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const firstNm = (srcMats[0]?.name || '').toLowerCase();
      // Selective shadow casting: only main exterior body shell, carbon aero & tires cast shadows!
      mesh.castShadow =
        firstNm === 'body_paint' ||
        firstNm === 'black_exterior_car_paint' ||
        firstNm.includes('ext_carbon') ||
        firstNm === 'tyre' ||
        firstNm.includes('paint_material');
      mesh.receiveShadow = true;

      const upgraded = srcMats.map((m) => {
        if (!m) return m;
        const cached = matCache.get(m);
        if (cached) return cached;

        const std = m as THREE.MeshStandardMaterial;
        const nm = (std.name || '').toLowerCase();
        const hasTex = Boolean(std.map);
        const roleKey = this.classifyMaterialRole(nm, hasTex);
        if (roleKey) {
          const pooled = roleMatPool.get(roleKey);
          if (pooled) {
            matCache.set(m, pooled);
            return pooled;
          }
        }

        const next = this.upgradeBmwMaterial(std);
        uniqueCompiled++;
        if (roleKey) roleMatPool.set(roleKey, next);
        matCache.set(m, next);
        return next;
      });
      mesh.material = Array.isArray(mesh.material) ? upgraded : upgraded[0];
    });

    this.modelRoot.add(carScene);
    this.modelRoot.updateMatrixWorld(true);

    // Wrap each native wheel/suspension hub around its exact bounding-box center so wheels spin & steer cleanly!
    this.setupWheelPivot(carScene, 'WHEEL_LF_5', 'SUSP_LF_1');
    this.setupWheelPivot(carScene, 'WHEEL_RF_7', 'SUSP_RF_3');
    this.setupWheelPivot(carScene, 'WHEEL_LR_6', null);
    this.setupWheelPivot(carScene, 'WHEEL_RR_8', null);

    // Attach TileShadowNode on primary left headlight when running on WebGPU backend (Feature #4a)
    if (isWebGPU && this.headlights[0]) {
      try {
        const hl = this.headlights[0];
        hl.castShadow = true;
        hl.shadow.mapSize.set(1024, 1024);
        hl.shadow.camera.near = 0.8;
        hl.shadow.camera.far = 70;
        hl.shadow.bias = -0.0005;
        hl.shadow.shadowNode = new TileShadowNode(hl, { tilesX: 2, tilesY: 2 });
      } catch (err) {
        console.warn('[HeroGT3Car] TileShadowNode fallback to standard light:', err);
        this.headlights[0].castShadow = false;
      }
    }

    this.isLoaded = true;
    console.info(`[HeroGT3Car] Loaded real BMW M4 Red-Eyes GLB (${this.wheelRigs.length} wheel pivots, ${uniqueCompiled} pooled TSL shaders)`);
  }

  private classifyMaterialRole(nm: string, hasTex: boolean): string | null {
    if (hasTex && !nm.includes('carbon') && !nm.includes('brake_disk')) return null;
    if (nm === 'body_paint' || nm === 'black_exterior_car_paint' || nm.includes('paint_material')) return 'paint_hero';
    if (nm.includes('carbon') && !hasTex) return 'carbon_irid';
    if (nm.includes('red_glass')) return 'glass_red';
    if (nm.includes('hl_drl_glass')) return 'glass_drl';
    if (nm.includes('hl_bulb_glass')) return 'glass_bulb';
    if (nm.includes('glass') || nm.includes('window')) return 'glass_clear';
    if (nm.includes('brake_disk')) return 'brake_disc';
    if (nm === 'led_headlight_l' || nm === 'led_headlight_r') return 'led_red_eye';
    if (nm === 'led_tailight' || nm.includes('mi_light_140101')) return 'led_tail';
    if (nm.includes('chrome') || nm === 'mirror' || nm === 'rims' || nm.includes('alium') || nm.includes('metall')) return 'metal_chrome';
    if (nm === 'tyre') return 'tire_wet';
    if (!hasTex && (nm.includes('pl_ao') || nm.includes('base_material') || nm.includes('plastic') || nm.includes('black'))) return 'dark_trim';
    return null;
  }

  private setupWheelPivot(
    carScene: THREE.Group,
    wheelNodeName: string,
    suspNodeName: string | null,
  ): void {
    const wheelNode = carScene.getObjectByName(wheelNodeName);
    if (!wheelNode || !wheelNode.parent) return;

    carScene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(wheelNode);
    if (box.isEmpty()) return;

    const worldCenter = new THREE.Vector3();
    box.getCenter(worldCenter);
    const parent = wheelNode.parent;
    const localCenter = parent.worldToLocal(worldCenter.clone());

    const steerPivot = new THREE.Group();
    steerPivot.name = `${wheelNodeName}_steer_pivot`;
    steerPivot.position.copy(localCenter);
    parent.add(steerPivot);

    const spinPivot = new THREE.Group();
    spinPivot.name = `${wheelNodeName}_spin_pivot`;
    steerPivot.add(spinPivot);

    // Reparent wheel preserving world transform so zero visual shift occurs
    spinPivot.attach(wheelNode);

    if (suspNodeName) {
      const suspNode = carScene.getObjectByName(suspNodeName);
      if (suspNode) {
        // Steering turns the caliper/knuckle with the front wheel without spinning it!
        steerPivot.attach(suspNode);
      }
    }

    this.wheelRigs.push({
      spinPivot,
      steerPivot: suspNodeName ? steerPivot : undefined,
      radius: WHEEL_RADIUS,
    });
  }

  private upgradeBmwMaterial(src: THREE.MeshStandardMaterial): THREE.Material {
    const nm = (src.name || '').toLowerCase();
    const isTransparent = src.transparent || src.alphaTest > 0 || src.opacity < 0.99;

    const phys = new THREE.MeshPhysicalNodeMaterial({
      name: src.name,
      color: src.color ? src.color.clone() : new THREE.Color(0xffffff),
      map: src.map ?? null,
      normalMap: src.normalMap ?? null,
      normalScale: src.normalScale ? src.normalScale.clone() : new THREE.Vector2(1, 1),
      roughnessMap: src.roughnessMap ?? null,
      metalnessMap: src.metalnessMap ?? null,
      aoMap: src.aoMap ?? null,
      emissiveMap: src.emissiveMap ?? null,
      roughness: typeof src.roughness === 'number' ? src.roughness : 0.4,
      metalness: typeof src.metalness === 'number' ? src.metalness : 0.1,
      opacity: src.opacity,
      transparent: isTransparent,
      alphaTest: src.alphaTest ?? 0,
      side: src.side,
      envMapIntensity: 1.35,
    });

    // Feature #13a: Dual-Layer Metallic-Flake Clearcoat Car Paint
    if (
      nm === 'body_paint' ||
      nm === 'black_exterior_car_paint' ||
      nm.includes('paint_material') ||
      nm.includes('coloured_material')
    ) {
      if (nm === 'body_paint') {
        // Rich deep metallic emerald-obsidian Isle of Man / frozen dark racing finish that catches overcast reflections beautifully
        phys.color.setHex(0x162124);
      }
      phys.metalness = 0.78;
      phys.roughness = 0.22;
      phys.clearcoat = 1.0;
      phys.clearcoatRoughness = 0.045;
      phys.envMapIntensity = 1.95;
      // Procedural high-frequency metallic micro-flake sparkle perturbation
      const flakeSeed = positionLocal.mul(220.0);
      const f1 = fract(sin(dot(flakeSeed, vec3(12.9898, 78.233, 37.719))).mul(43758.5453));
      const f2 = fract(sin(dot(flakeSeed, vec3(39.346, 11.135, 83.155))).mul(24634.6345));
      const flakePerturb = vec3(f1.sub(0.5), f2.sub(0.5), float(0.0)).mul(0.045);
      phys.normalNode = normalize(normalLocal.add(flakePerturb));
      phys.roughnessNode = mix(float(0.16), float(0.28), f1);
      return phys;
    }

    // Feature #13b: Thin-Film Iridescent Carbon Fiber Aero
    if (nm.includes('carbon')) {
      phys.metalness = 0.35;
      phys.roughness = 0.24;
      phys.clearcoat = 1.0;
      phys.clearcoatRoughness = 0.07;
      phys.iridescence = 0.42;
      phys.iridescenceIOR = 1.45;
      phys.iridescenceThicknessMinimum = 180;
      phys.iridescenceThicknessMaximum = 420;
      phys.envMapIntensity = 1.65;
      return phys;
    }

    // Feature #13c: Chromatic Glass Dispersion (windows, headlight lenses, taillight covers)
    if (nm.includes('glass') || nm.includes('window')) {
      phys.ior = 1.52;
      phys.dispersion = 0.48;
      phys.clearcoat = 1.0;
      phys.clearcoatRoughness = 0.03;
      phys.roughness = 0.04;
      phys.metalness = 0.0;
      phys.envMapIntensity = 1.9;
      phys.transparent = true;
      phys.depthWrite = false;
      if (nm.includes('red_glass')) {
        phys.color.setHex(0x6e0808);
        phys.opacity = 0.56;
      } else if (nm.includes('hl_drl_glass')) {
        // Iconic BMW M4 "Red Eyes" DRL light guides!
        phys.color.setHex(0xff1e10);
        phys.opacity = 0.85;
        phys.emissiveNode = vec3(4.2, 0.16, 0.08);
      } else if (nm.includes('hl_bulb_glass')) {
        phys.color.setHex(0xf4f8ff);
        phys.opacity = 0.90;
        phys.emissiveNode = vec3(2.8, 3.0, 3.4);
      } else {
        phys.opacity = Math.min(0.46, Math.max(0.24, src.opacity));
      }
      return phys;
    }

    // Feature #12a: Incandescent Carbon-Ceramic Brake Discs (heat-reactive black-body glow!)
    if (nm.includes('brake_disk')) {
      phys.metalness = 0.82;
      phys.roughness = 0.36;
      phys.envMapIntensity = 1.3;
      const cherry = vec3(1.6, 0.14, 0.02);
      const orange = vec3(4.4, 1.15, 0.14);
      const hotCol = mix(cherry, orange, smoothstep(float(0.35), float(0.95), this.brakeTempUniform));
      phys.emissiveNode = hotCol.mul(pow(this.brakeTempUniform, float(1.4)));
      return phys;
    }

    // Feature #12b: Iconic Red-Eyes LEDs & Dynamic Braking Taillight Bar
    if (nm === 'led_headlight_l' || nm === 'led_headlight_r') {
      phys.color.setHex(0xff120c);
      phys.emissiveNode = vec3(5.6, 0.22, 0.09);
      return phys;
    }
    if (nm === 'led_tailight' || nm.includes('mi_light_140101')) {
      phys.color.setHex(0xcc0c0c);
      phys.emissiveNode = vec3(1.0, 0.04, 0.02).mul(
        mix(float(2.0), float(8.5), clamp(vehicleBrakeUniform, float(0.0), float(1.0))),
      );
      return phys;
    }

    // Glossy mirror chrome & forged rims
    if (nm.includes('chrome') || nm === 'mirror' || nm === 'rims' || nm.includes('alium') || nm.includes('metall')) {
      phys.metalness = Math.max(0.85, phys.metalness);
      phys.roughness = Math.min(0.22, Math.max(0.04, phys.roughness));
      phys.clearcoat = 0.6;
      phys.envMapIntensity = 1.8;
      return phys;
    }

    // Damp rubber tires
    if (nm === 'tyre') {
      phys.metalness = 0.0;
      phys.roughness = 0.68;
      phys.clearcoat = 0.18;
      phys.clearcoatRoughness = 0.38;
      phys.envMapIntensity = 0.85;
      return phys;
    }

    return phys;
  }

  public setVisible(visible: boolean): void {
    this.vehicleSlot.bodyAnchor.visible = visible;
  }

  public update(dt: number, speedMps: number, brakeIntensity: number, steerAngle: number): void {
    const cDt = Math.max(0, Math.min(dt, 0.05));

    // Spin wheels smoothly forward (GLB rotated π around Y -> local +X spin moves car forward along -Z)
    this.wheelSpinAngle += (speedMps * cDt) / WHEEL_RADIUS;
    for (const rig of this.wheelRigs) {
      rig.spinPivot.rotation.x = this.wheelSpinAngle;
      if (rig.steerPivot) {
        rig.steerPivot.rotation.y = -steerAngle;
      }
    }

    // Heat up carbon-ceramic brake discs rapidly under heavy decel, cool exponentially when released
    const heatIn = brakeIntensity * Math.min(1.4, speedMps / 22.0) * 1.15;
    const coolOut = 0.18 + (speedMps / 70.0) * 0.25;
    this.brakeTemp = Math.max(0, Math.min(1, this.brakeTemp + (heatIn - coolOut * this.brakeTemp) * cDt));
    this.brakeTempUniform.value = this.brakeTemp;

    const glow = this.brakeTemp * this.brakeTemp;
    for (const pl of this.brakeLights) {
      pl.intensity = glow * 6.5;
    }

    // Quad exhaust off-throttle backfire pops when braking hard from high speed
    if (brakeIntensity > 0.45 && speedMps > 16.0) {
      this.backfirePulse = Math.min(1.0, this.backfirePulse + cDt * 7.5);
    } else {
      this.backfirePulse = Math.max(0.0, this.backfirePulse - cDt * 5.2);
    }
    const flicker = 0.55 + 0.45 * Math.sin(performance.now() * 0.055);
    const bfVal = this.backfirePulse * flicker;
    this.backfireUniform.value = bfVal;
    for (const f of this.backfireMeshes) {
      f.visible = bfVal > 0.08;
      f.scale.set(0.9 + bfVal * 0.35, 0.9 + bfVal * 0.35, 0.65 + bfVal * 0.85);
    }

    // Heat-haze shimmer stronger when hot/fast/braking
    this.heatUniform.value = Math.min(1.0, 0.22 + (speedMps / 65.0) * 0.48 + this.brakeTemp * 0.42);

    // Subtle visual warning if not yet loaded
    if (!this.isLoaded) return;
  }

  public dispose(): void {
    this.backfireMat.dispose();
    this.heatMat.dispose();
    for (const f of this.backfireMeshes) f.geometry.dispose();
    for (const h of this.heatMeshes) h.geometry.dispose();
  }
}
