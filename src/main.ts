import './style.css';
import * as THREE from 'three/webgpu';
import { loadAssetBank } from './world/AssetBank';
import { buildProcTreeBank } from './world/ProcTreeBank';
import { loadNordschleifeData, type NordschleifeTrack } from './road/nordschleife';
import { SkyAndLighting, type GradePreset, type PipelineMode, type QualityLevel } from './world/SkyAndLighting';
import { TrackChunkManager } from './world/TrackChunkManager';
import { EifelWorld } from './world/EifelWorld';
import { NurburgLandmarks } from './world/NurburgLandmarks';
import { GrassField } from './world/GrassField';
import { DustMotes } from './world/DustMotes';
import { AutumnLeaves } from './world/AutumnLeaves';
import { VolumetricClouds } from './world/VolumetricClouds';
import { AmbientAudio } from './world/AmbientAudio';
import { VehicleSlot } from './world/VehicleSlot';
import { HeroGT3Car } from './world/HeroGT3Car';
import { DynamicTrackSurface } from './world/DynamicTrackSurface';
import { VehicleDynamicsVFX } from './world/VehicleDynamicsVFX';
import { RainField } from './world/RainAndLensDroplets';
import { VolumetricEifelMist } from './world/VolumetricEifelMist';
import { PathTracerAndBVH } from './world/PathTracerAndBVH';
import { RoadCruiser, type CameraMode } from './camera/RoadCruiser';
import {
  rainIntensityUniform,
  roadWetness,
  vehicleBrakeUniform,
  vehiclePosUniform,
  vehicleSpeedUniform,
  vehicleVelUniform,
  windTime,
} from './world/tslShared';

declare global {
  interface Window {
    __DEBUG__?: {
      jumpTo: (s: number, lateral?: number) => void;
      jumpToSection: (name: string, lateral?: number) => boolean;
      lookAtLandmark: (name: string) => boolean;
      setCameraMode: (mode: CameraMode) => void;
      setAutoCruise: (on: boolean) => void;
      setPaused: (on: boolean) => void;
      setQuality: (level: QualityLevel) => void;
      setGrade: (preset: GradePreset) => void;
      setWetness: (v: number) => void;
      setRain: (v: number) => void;
      setBrake: (v: number | null) => void;
      setPathTracing: (on: boolean) => void;
      setPipeline: (mode: PipelineMode) => Promise<PipelineMode>;
      stepFrames: (count: number, dt?: number) => void;
      getSections: () => string[];
      getStats: () => {
        s: number;
        km: number;
        section: string;
        elevationM: number;
        gradePct: number;
        totalLengthM: number;
        fps: number;
        calls: number;
        triangles: number;
        quality: QualityLevel;
        grade: GradePreset;
        wetness: number;
        rain: number;
        brakeTemp: number;
        pathTracing: boolean;
        ptSamples: number;
        bvhTris: number;
        pipeline: PipelineMode;
        backend: 'WebGPU' | 'WebGL2';
        featuresCount: number;
        ready: boolean;
      };
    };
  }
}

const canvas = document.getElementById('scene') as HTMLCanvasElement;
const loaderEl = document.getElementById('loader') as HTMLDivElement;
const loaderStatus = document.getElementById('loader-status') as HTMLParagraphElement;
const loaderBar = document.getElementById('loader-bar') as HTMLDivElement;
const loaderDetail = document.getElementById('loader-detail') as HTMLDivElement;

const hudEl = document.getElementById('hud') as HTMLDivElement;
const biomePill = document.getElementById('biome-pill') as HTMLDivElement;
const elevPill = document.getElementById('elev-pill') as HTMLDivElement;
const cameraPill = document.getElementById('camera-pill') as HTMLDivElement;
const sectionSelect = document.getElementById('section-select') as HTMLSelectElement;
const btnCastle = document.getElementById('btn-castle') as HTMLButtonElement;
const statsPill = document.getElementById('stats-pill') as HTMLDivElement;
const speedVal = document.getElementById('speed-val') as HTMLSpanElement;
const distVal = document.getElementById('dist-val') as HTMLSpanElement;
const lapVal = document.getElementById('lap-val') as HTMLSpanElement;
const timeVal = document.getElementById('time-val') as HTMLSpanElement;
const btnQuality = document.getElementById('btn-quality') as HTMLButtonElement;
const btnWet = document.getElementById('btn-wet') as HTMLButtonElement;
const btnRain = document.getElementById('btn-rain') as HTMLButtonElement;
const btnPt = document.getElementById('btn-pt') as HTMLButtonElement;
const btnGrade = document.getElementById('btn-grade') as HTMLButtonElement;
const btnAudio = document.getElementById('btn-audio') as HTMLButtonElement;
const minimapCanvas = document.getElementById('minimap') as HTMLCanvasElement;

function formatLapTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s < 10 ? '0' : ''}${s.toFixed(1)}`;
}

function createMinimapRenderer(track: NordschleifeTrack) {
  const ctx = minimapCanvas.getContext('2d')!;
  const W = minimapCanvas.width;
  const H = minimapCanvas.height;
  const pad = 12;

  let minX = Infinity;
  let maxX = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < track.count; i += 4) {
    const x = track.samples[i * 16];
    const z = track.samples[i * 16 + 2];
    pts.push([x, z]);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const span = Math.max(maxX - minX, maxZ - minZ);
  const scale = (W - pad * 2) / span;
  const ox = (W - (maxX - minX) * scale) * 0.5;
  const oz = (H - (maxZ - minZ) * scale) * 0.5;

  const toMap = (x: number, z: number): [number, number] => [
    ox + (x - minX) * scale,
    oz + (z - minZ) * scale,
  ];

  // Pre-render static track outline onto offscreen canvas for ultra-fast blitting
  const bg = document.createElement('canvas');
  bg.width = W;
  bg.height = H;
  const bctx = bg.getContext('2d')!;
  bctx.strokeStyle = 'rgba(235, 240, 244, 0.78)';
  bctx.lineWidth = 2.6;
  bctx.beginPath();
  pts.forEach(([x, z], idx) => {
    const [mx, my] = toMap(x, z);
    if (idx === 0) bctx.moveTo(mx, my);
    else bctx.lineTo(mx, my);
  });
  bctx.closePath();
  bctx.stroke();

  // Castle pin
  const [cx, cy] = toMap(track.world.castle.x, track.world.castle.z);
  bctx.fillStyle = '#f2b838';
  bctx.beginPath();
  bctx.arc(cx, cy, 4, 0, Math.PI * 2);
  bctx.fill();
  bctx.fillStyle = 'rgba(242, 184, 56, 0.9)';
  bctx.font = 'bold 9px sans-serif';
  bctx.fillText('Burg', cx + 5, cy + 3);

  // T13 start line dot
  const [sx, sy] = toMap(track.samples[0], track.samples[2]);
  bctx.fillStyle = '#38e06c';
  bctx.beginPath();
  bctx.arc(sx, sy, 3.2, 0, Math.PI * 2);
  bctx.fill();

  return (carX: number, carZ: number) => {
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(bg, 0, 0);
    const [px, py] = toMap(carX, carZ);
    ctx.fillStyle = '#ff3b30';
    ctx.beginPath();
    ctx.arc(px, py, 4.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.4;
    ctx.stroke();
  };
}

async function start() {
  const probeCanvas = document.createElement('canvas');
  const tempGl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
  const maxAniso = tempGl
    ? (() => {
        const ext = tempGl.getExtension('EXT_texture_filter_anisotropic');
        return ext ? (tempGl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT) as number) : 4;
      })()
    : 8;

  const track = await loadNordschleifeData((pct, label) => {
    loaderStatus.textContent = label;
    loaderBar.style.width = `${Math.max(4, pct)}%`;
    loaderDetail.textContent = `${pct}%`;
  });

  // Populate quick-jump selector
  const iconicNames = [
    'T13', 'Hatzenbach', 'Quiddelbacher Höhe', 'Flugplatz', 'Schwedenkreuz',
    'Aremberg', 'Fuchsröhre', 'Adenauer Forst', 'Metzgesfeld', 'Kallenhard',
    'Wehrseifen', 'Breidscheid', 'Exmühle', 'Bergwerk', 'Kesselchen',
    'Karussell', 'Hohe Acht', 'Wippermann', 'Brünnchen', 'Pflanzgarten',
    'Stefan-Bellof-S', 'Mini-Karussell', 'Galgenkopf', 'Döttinger Höhe', 'Tiergarten',
  ];
  for (const name of iconicNames) {
    const sec = track.findSectionByName(name);
    if (!sec) continue;
    const opt = document.createElement('option');
    opt.value = sec.name;
    opt.textContent = `${sec.kmMark.toFixed(1)} km — ${sec.name}`;
    sectionSelect.appendChild(opt);
  }

  const assets = await loadAssetBank(maxAniso, (pct, label) => {
    loaderStatus.textContent = label;
    loaderBar.style.width = `${Math.max(10, 10 + pct * 0.85)}%`;
    loaderDetail.textContent = `${Math.round(10 + pct * 0.85)}%`;
  });

  loaderStatus.textContent = 'Growing ProcThreeTree Eifel forest species…';
  const procTrees = buildProcTreeBank(assets);

  loaderStatus.textContent = 'Building 20.8 km Nordschleife, Eifel DEM & Burg Nürburg…';
  const tStart = performance.now();
  const lighting = new SkyAndLighting(canvas, assets.hdri.cloudy, assets.textures.eifelSky);
  await lighting.init();
  btnGrade.textContent = 'Eifel';
  console.info(`[Startup] init done in ${Math.round(performance.now() - tStart)}ms (${lighting.backendName})`);

  // Auto-enable WebGPU GPU-driven MeshletDrawingPipeline when running on true WebGPU backend
  if (lighting.backendName === 'WebGPU') {
    void lighting.setDrawingPipelineMode('meshlet');
  }

  const dynamicSurface = new DynamicTrackSurface(track.totalLength);

  const eifelWorld = new EifelWorld(track, assets);
  lighting.scene.add(eifelWorld.group);

  const landmarks = new NurburgLandmarks(track, assets);
  lighting.scene.add(landmarks.group);

  const chunks = new TrackChunkManager(
    lighting.scene,
    track,
    assets,
    procTrees,
    dynamicSurface,
    lighting.roadReflector,
  );

  const grassField = new GrassField(
    assets.textures.grassStrainsAtlas,
    assets.textures.grassStrainsNor,
    lighting.getQuality(),
  );
  lighting.scene.add(grassField.group);

  const dustMotes = new DustMotes();
  lighting.scene.add(dustMotes.mesh);

  const autumnLeaves = new AutumnLeaves();
  lighting.scene.add(autumnLeaves.mesh);

  const volumetricClouds = new VolumetricClouds();
  volumetricClouds.mesh.visible = false; // Overcast Eifel sky dome replaces orange sunset clouds
  lighting.scene.add(volumetricClouds.mesh);

  const volumetricMist = new VolumetricEifelMist();
  lighting.scene.add(volumetricMist.mesh);

  const rainField = new RainField();
  lighting.scene.add(rainField.mesh);

  const vehicleVfx = new VehicleDynamicsVFX(lighting.getPrePassDepth());
  lighting.scene.add(vehicleVfx.group);

  const pathTracer = new PathTracerAndBVH(assets.textures.eifelSky);

  const ambientAudio = new AmbientAudio();
  const vehicleSlot = new VehicleSlot();
  lighting.scene.add(vehicleSlot.root);

  loaderStatus.textContent = 'Loading BMW M4 Red-Eyes GLB & upgrading TSL shaders…';
  const heroCar = new HeroGT3Car(vehicleSlot);
  try {
    const tCar = performance.now();
    await heroCar.load(lighting.backendName === 'WebGPU', (pct) => {
      loaderDetail.textContent = `BMW M4 ${pct}%`;
    });
    console.info(`[Startup] BMW loaded in ${Math.round(performance.now() - tCar)}ms`);
  } catch (err) {
    console.error('[HeroGT3Car] Failed to load bmw_m4_redeyes_opt.glb:', err);
  }

  const cruiser = new RoadCruiser(vehicleSlot, (mode) => {
    cameraPill.textContent = `Cam: ${mode}`;
  });

  const drawMinimap = createMinimapRenderer(track);
  const wheelWorldPositions: THREE.Vector3[] = [];

  const stepSimulation = (dt: number, zeroBlur = false) => {
    windTime.value += dt;
    const p = cruiser.update(dt, lighting.camera);
    vehiclePosUniform.value.copy(p);
    vehicleVelUniform.value.copy(cruiser.worldVelocity);
    vehicleSpeedUniform.value = cruiser.speed;
    vehicleBrakeUniform.value = cruiser.brakeIntensity;

    vehicleSlot.getWheelWorldPositions(wheelWorldPositions);
    heroCar.update(dt, cruiser.speed, cruiser.brakeIntensity, cruiser.steerAngle);

    dynamicSurface.update(
      dt,
      track,
      cruiser.s,
      cruiser.lateral,
      cruiser.speed,
      cruiser.brakeIntensity,
      cruiser.lastSample.curvature,
      p,
      wheelWorldPositions,
    );

    vehicleVfx.update(
      dt,
      lighting.camera,
      track,
      cruiser.s,
      cruiser.lateral,
      cruiser.speed,
      cruiser.yawRate,
      p,
      cruiser.lastSample.tangent,
      cruiser.lastSample.right,
      wheelWorldPositions,
    );

    volumetricClouds.update(lighting.camera.position);
    volumetricMist.update(lighting.camera.position);
    rainField.update(lighting.camera.position);
    chunks.update(cruiser.s, lighting.camera.position);
    grassField.update(cruiser.s);
    lighting.update(p, cruiser.currentBiome, zeroBlur ? 0 : cruiser.speed, cruiser.lastSample.tangent);

    if (pathTracer.active) {
      pathTracer.renderFrame(lighting.renderer, lighting.camera);
      btnPt.textContent = `PT: ${pathTracer.sampleCount}spp`;
    } else {
      lighting.render();
    }
    drawMinimap(cruiser.lastSample.pos.x, cruiser.lastSample.pos.z);
  };

  const refreshAtCurrentState = (zeroBlur = false) => {
    stepSimulation(0.016, zeroBlur);
  };

  const tFirst = performance.now();
  refreshAtCurrentState(true);
  console.info(`[Startup] first frame rendered in ${Math.round(performance.now() - tFirst)}ms`);

  const qualities: QualityLevel[] = ['Ultra', 'High', 'Medium', 'Low'];
  const cycleQuality = () => {
    const nextIdx = (qualities.indexOf(lighting.getQuality()) + 1) % qualities.length;
    const next = qualities[nextIdx];
    lighting.setQuality(next);
    grassField.setQuality(next);
    grassField.update(cruiser.s);
    btnQuality.textContent = next;
  };

  const grades: GradePreset[] = ['Eifel Film', 'Kodak 2383', 'Raw AgX'];
  const gradeLabel = (g: GradePreset) => (g === 'Eifel Film' ? 'Eifel' : g === 'Kodak 2383' ? '2383' : 'Raw AgX');
  const cycleGrade = () => {
    const nextIdx = (grades.indexOf(lighting.getGrade()) + 1) % grades.length;
    const next = grades[nextIdx];
    lighting.setGrade(next);
    btnGrade.textContent = gradeLabel(next);
  };

  const wetStates: { label: string; value: number }[] = [
    { label: 'Damp', value: 0.72 },
    { label: 'Wet', value: 1.0 },
    { label: 'Dry', value: 0.0 },
  ];
  let wetIdx = 0;
  const cycleWet = () => {
    wetIdx = (wetIdx + 1) % wetStates.length;
    roadWetness.value = wetStates[wetIdx].value;
    btnWet.textContent = wetStates[wetIdx].label;
  };

  const rainStates: { label: string; value: number }[] = [
    { label: 'Clear', value: 0.0 },
    { label: 'Drizzle', value: 0.45 },
    { label: 'Storm', value: 0.95 },
  ];
  let rainIdx = 0;
  const cycleRain = () => {
    rainIdx = (rainIdx + 1) % rainStates.length;
    const val = rainStates[rainIdx].value;
    rainIntensityUniform.value = val;
    btnRain.textContent = rainStates[rainIdx].label;
    if (val >= 0.45 && roadWetness.value < 0.72) {
      roadWetness.value = val >= 0.9 ? 1.0 : 0.72;
      btnWet.textContent = roadWetness.value >= 0.9 ? 'Wet' : 'Damp';
    }
  };

  const togglePathTracing = () => {
    const next = !pathTracer.active;
    if (next) {
      const cp = cruiser.lastSample.pos;
      pathTracer.rebuildBVH(lighting.scene, new THREE.Vector3(cp.x, cp.y, cp.z), 95);
      pathTracer.active = true;
      btnPt.textContent = 'PT: 0spp';
      pathTracer.renderFrame(lighting.renderer, lighting.camera);
    } else {
      pathTracer.active = false;
      btnPt.textContent = 'PT';
      lighting.render();
    }
  };

  const toggleAudio = () => {
    const on = ambientAudio.toggle();
    btnAudio.textContent = on ? 'Audio: On' : 'Audio: Off';
  };

  sectionSelect.addEventListener('change', () => {
    const val = sectionSelect.value;
    if (!val) return;
    const sec = track.findSectionByName(val);
    if (sec) {
      cruiser.cameraMode = 'Chase';
      cameraPill.textContent = 'Cam: Chase';
      cruiser.jumpTo(sec.sMid);
      refreshAtCurrentState();
    }
    sectionSelect.blur();
  });

  btnCastle.addEventListener('click', () => {
    cruiser.clearCustomCamera();
    cruiser.cameraMode = 'Castle Overview';
    cameraPill.textContent = 'Cam: Castle Overview';
    refreshAtCurrentState();
  });

  btnQuality.addEventListener('click', cycleQuality);
  btnWet.addEventListener('click', cycleWet);
  btnRain.addEventListener('click', cycleRain);
  btnPt.addEventListener('click', togglePathTracing);
  btnGrade.addEventListener('click', cycleGrade);
  btnAudio.addEventListener('click', toggleAudio);
  window.addEventListener('keydown', (e) => {
    if (e.code === 'KeyQ') cycleQuality();
    else if (e.code === 'KeyR') cycleWet();
    else if (e.code === 'KeyN') cycleRain();
    else if (e.code === 'KeyP') togglePathTracing();
    else if (e.code === 'KeyG') cycleGrade();
    else if (e.code === 'KeyM') toggleAudio();
  });
  window.addEventListener('resize', () => lighting.resize());

  let lastFps = 60;
  let frameCount = 0;
  let fpsTimer = performance.now();
  let lastTime = performance.now();
  let lastCalls = 0;
  let lastTris = 0;
  let paused = new URLSearchParams(window.location.search).get('capture') === '1';

  const syncHud = () => {
    const sec = track.getSectionAt(cruiser.s);
    const kmNow = cruiser.s / 1000;
    const gradePct = cruiser.lastSample.slope * 100;
    speedVal.textContent = String(Math.round(cruiser.speed * 3.6));
    distVal.textContent = kmNow.toFixed(2);
    lapVal.textContent = String(cruiser.lapCount);
    timeVal.textContent = formatLapTime(cruiser.lapTimeSec);
    biomePill.textContent = `${sec.name} · ${kmNow.toFixed(1)} km`;
    elevPill.textContent = `${Math.round(cruiser.lastSample.elevationM)} m ASL · ${gradePct >= 0 ? '+' : ''}${gradePct.toFixed(1)}%`;
    const trisLabel = lastTris >= 1_000_000 ? `${(lastTris / 1_000_000).toFixed(1)}M` : `${(lastTris / 1000).toFixed(0)}k`;
    const pipeTag = lighting.pipelineMode !== 'standard' ? `·${lighting.pipelineMode}` : '';
    statsPill.textContent = `${lighting.backendName}${pipeTag} · ${lastFps} FPS · ${lastCalls} calls · ${trisLabel} tris`;
    drawMinimap(cruiser.lastSample.pos.x, cruiser.lastSample.pos.z);
  };

  const readDrawCalls = () => {
    const infoRender = lighting.renderer.info.render as { drawCalls?: number; calls: number };
    return infoRender.drawCalls ?? infoRender.calls;
  };

  window.__DEBUG__ = {
    jumpTo: (s: number, lateral = 0.0) => {
      cruiser.jumpTo(s, lateral);
      refreshAtCurrentState(true);
      lastCalls = readDrawCalls();
      lastTris = lighting.renderer.info.render.triangles;
      syncHud();
    },
    jumpToSection: (name: string, lateral = 0.0) => {
      const sec = track.findSectionByName(name);
      if (!sec) return false;
      cruiser.cameraMode = 'Chase';
      cameraPill.textContent = 'Cam: Chase';
      cruiser.jumpTo(sec.sMid, lateral);
      refreshAtCurrentState(true);
      lastCalls = readDrawCalls();
      lastTris = lighting.renderer.info.render.triangles;
      syncHud();
      return true;
    },
    lookAtLandmark: (name: string) => {
      const q = name.toLowerCase();
      if (q.includes('valley') || q.includes('scurve')) {
        const sec = track.findSectionByName('Wehrseifen') || track.findSectionByName('Hatzenbach');
        const s0 = sec ? sec.sMid - 35 : 7460;
        const p = track.sampleRoad(s0);
        const ahead = track.sampleRoad(s0 + 165);
        cruiser.setCustomCamera(
          new THREE.Vector3(p.pos.x - p.tangent.x * 26, p.pos.y + 38.0, p.pos.z - p.tangent.z * 26),
          new THREE.Vector3(ahead.pos.x, ahead.pos.y + 2.0, ahead.pos.z),
        );
        cameraPill.textContent = 'Cam: Valley Overlook';
        refreshAtCurrentState(true);
        syncHud();
        return true;
      }
      if (q.includes('castle') || q.includes('burg')) {
        const c = track.world.castle;
        const baseY = track.sampleDemHeight(c.x, c.z);
        cruiser.setCustomCamera(
          new THREE.Vector3(c.x + 125, baseY + 46, c.z + 125),
          new THREE.Vector3(c.x, baseY + 14, c.z),
        );
        cameraPill.textContent = 'Cam: Burg Nürburg';
        refreshAtCurrentState(true);
        lastCalls = readDrawCalls();
        lastTris = lighting.renderer.info.render.triangles;
        syncHud();
        return true;
      }
      const sec = track.findSectionByName(name);
      if (!sec) return false;
      cruiser.clearCustomCamera();
      cruiser.jumpTo(sec.sMid, 0.0);
      refreshAtCurrentState(true);
      syncHud();
      return true;
    },
    setCameraMode: (mode) => {
      cruiser.clearCustomCamera();
      cruiser.cameraMode = mode;
      cameraPill.textContent = `Cam: ${mode}`;
      refreshAtCurrentState();
      lighting.render();
    },
    setAutoCruise: (on) => {
      cruiser.autoCruise = on;
    },
    setPaused: (on) => {
      paused = on;
    },
    setQuality: (level) => {
      lighting.setQuality(level);
      grassField.setQuality(level);
      grassField.update(cruiser.s);
      btnQuality.textContent = level;
    },
    setGrade: (preset) => {
      lighting.setGrade(preset);
      btnGrade.textContent = gradeLabel(preset);
    },
    setWetness: (v) => {
      roadWetness.value = v;
      btnWet.textContent = v >= 0.8 ? 'Wet' : v >= 0.25 ? 'Damp' : 'Dry';
    },
    setRain: (v) => {
      rainIntensityUniform.value = Math.max(0, Math.min(1, v));
      btnRain.textContent = v >= 0.75 ? 'Storm' : v >= 0.2 ? 'Drizzle' : 'Clear';
    },
    setBrake: (v) => {
      cruiser.brakeOverride = v;
      if (v !== null) heroCar.brakeTemp = Math.max(heroCar.brakeTemp, v);
    },
    setPathTracing: (on) => {
      if (on && !pathTracer.active) togglePathTracing();
      else if (!on && pathTracer.active) togglePathTracing();
    },
    setPipeline: (mode) => lighting.setDrawingPipelineMode(mode),
    stepFrames: (count, dt = 0.032) => {
      for (let i = 0; i < count; i++) {
        stepSimulation(dt, i === count - 1);
      }
      lastCalls = readDrawCalls();
      lastTris = lighting.renderer.info.render.triangles;
      syncHud();
    },
    getSections: () => track.meta.sections.map((s) => s.name),
    getStats: () => {
      const sec = track.getSectionAt(cruiser.s);
      return {
        s: cruiser.s,
        km: cruiser.s / 1000,
        section: sec.name,
        elevationM: cruiser.lastSample.elevationM,
        gradePct: cruiser.lastSample.slope * 100,
        totalLengthM: track.totalLength,
        fps: lastFps,
        calls: lastCalls,
        triangles: lastTris,
        quality: lighting.getQuality(),
        grade: lighting.getGrade(),
        wetness: roadWetness.value,
        rain: rainIntensityUniform.value,
        brakeTemp: heroCar.brakeTemp,
        pathTracing: pathTracer.active,
        ptSamples: pathTracer.sampleCount,
        bvhTris: pathTracer.bvhTriCount,
        pipeline: lighting.pipelineMode,
        backend: lighting.backendName,
        featuresCount: 16,
        ready: true,
      };
    },
  };

  lastCalls = readDrawCalls();
  lastTris = lighting.renderer.info.render.triangles;
  syncHud();

  loaderEl.classList.add('hidden');
  hudEl.classList.remove('hidden');
  setTimeout(() => loaderEl.remove(), 500);

  const animate = (now: number) => {
    requestAnimationFrame(animate);
    const dt = Math.max(0, (now - lastTime) * 0.001);
    lastTime = now;
    if (paused) return;

    stepSimulation(dt, false);
    ambientAudio.update(cruiser.speed, cruiser.currentBiome);

    lastCalls = readDrawCalls();
    lastTris = lighting.renderer.info.render.triangles;
    frameCount++;
    if (now - fpsTimer >= 350) {
      lastFps = Math.round((frameCount * 1000) / (now - fpsTimer));
      frameCount = 0;
      fpsTimer = now;
      syncHud();
    }
  };

  requestAnimationFrame(animate);
}

start().catch((err) => {
  console.error('Failed to start Nürburgring Nordschleife:', err);
  loaderStatus.textContent = `Load error: ${err instanceof Error ? err.message : String(err)}`;
  loaderBar.style.background = '#e06c65';
});
