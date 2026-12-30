/**
 * Real-world Nürburgring Nordschleife closed-loop circuit, EU-DEM 25m Eifel terrain,
 * OSM forest mask, and landmark metadata loader & pure math evaluator.
 */

export interface TrackSectionMeta {
  name: string;
  sStart: number;
  sEnd: number;
  sMid: number;
  kmMark: number;
  elevationM: number;
  widthM: number;
}

export interface BridgeMeta {
  wayId: number;
  name: string;
  sStart: number;
  sEnd: number;
  sMid: number;
  widthM: number;
  lengthM: number;
}

export interface KmMarkerMeta {
  km: number;
  s: number;
  x: number;
  y: number;
  z: number;
  elevationM: number;
}

export interface DemConfig {
  originX: number;
  originZ: number;
  sizeM: number;
  gridRes: number;
  baseEle: number;
}

export interface TrackMeta {
  name: string;
  originLat: number;
  originLon: number;
  baseElevationM: number;
  totalLength: number;
  sampleSpacing: number;
  sampleCount: number;
  floatsPerSample: number;
  minElevationM: number;
  maxElevationM: number;
  maxGradePct: number;
  sections: TrackSectionMeta[];
  bridges: BridgeMeta[];
  kmMarkers: KmMarkerMeta[];
  demConfig: DemConfig;
}

export interface BuildingData {
  x: number;
  y: number;
  z: number;
  w: number;
  d: number;
  h: number;
  yaw: number;
  color: string;
  roof: string;
}

export interface CastleData {
  name: string;
  x: number;
  y: number;
  z: number;
  elevationM: number;
  polygon: [number, number][];
}

export interface GpPolyline {
  name: string;
  pts: [number, number, number][];
}

export interface WorldLandmarkData {
  castle: CastleData;
  buildings: BuildingData[];
  grandstands: BuildingData[];
  gpTrack: GpPolyline[];
  osmTrees?: [number, number, number, number][]; // [x, y, z, leafType: 0=needle, 1=broad, 2=mixed]
}

export interface LandcoverSample {
  conifer: number;
  deciduous: number;
  bush: number;
  grassClass: number; // ~0.94 mowed turf, ~0.59 wild meadow, ~0.24 forest floor, ~0.0 rock/village
}

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface TrackSample {
  s: number;
  pos: Vec3Like;
  tangent: Vec3Like;
  right: Vec3Like;
  halfWidth: number;
  curvature: number;
  slope: number;
  bank: number;
  karussell: number;
  bridge: number;
  kerbL: number;
  kerbR: number;
  catchFenceL: number;
  catchFenceR: number;
  graffiti: number;
  sectionIdx: number;
  /** Real elevation in meters above sea level */
  elevationM: number;
  /** Legacy compatibility field (0..1) */
  biome: number;
}

const FLOATS_PER_SAMPLE = 16;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Deterministic PRNG (Mulberry32). */
export function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash2(ix: number, iz: number): number {
  const n = Math.sin(ix * 127.1 + iz * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

export function noise2D(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

export function fbm2D(x: number, z: number, octaves = 3): number {
  let sum = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * noise2D(x * freq, z * freq);
    norm += amp;
    amp *= 0.5;
    freq *= 2.04;
  }
  return sum / norm;
}

export class NordschleifeTrack {
  public readonly meta: TrackMeta;
  public readonly samples: Float32Array;
  public readonly dem: Float32Array;
  public readonly forestMask: Uint8Array;
  public readonly landcover: Uint8Array; // RGBA 256x256: R=conifer, G=decid, B=bush, A=grassClass
  public readonly world: WorldLandmarkData;
  public readonly totalLength: number;
  public readonly spacing: number;
  public readonly count: number;
  public readonly demRes: number;
  public readonly demOriginX: number;
  public readonly demOriginZ: number;
  public readonly demSizeM: number;
  public readonly baseEle: number;

  /** Spatial coarse lookup cache for fast distance-to-track queries. */
  public readonly coarseXZ: Float32Array;
  public readonly coarseBridge: Uint8Array;

  constructor(
    meta: TrackMeta,
    samples: Float32Array,
    dem: Float32Array,
    forestMask: Uint8Array,
    landcover: Uint8Array,
    world: WorldLandmarkData,
  ) {
    this.meta = meta;
    this.samples = samples;
    this.dem = dem;
    this.forestMask = forestMask;
    this.landcover = landcover;
    this.world = world;
    this.totalLength = meta.totalLength;
    this.spacing = meta.sampleSpacing;
    this.count = meta.sampleCount;
    this.demRes = meta.demConfig.gridRes;
    this.demOriginX = meta.demConfig.originX;
    this.demOriginZ = meta.demConfig.originZ;
    this.demSizeM = meta.demConfig.sizeM;
    this.baseEle = meta.demConfig.baseEle;

    // Precompute every 2nd sample (~8m) for fast spatial queries
    const step = 2;
    const nCoarse = Math.ceil(this.count / step);
    this.coarseXZ = new Float32Array(nCoarse * 3); // x, z, y
    this.coarseBridge = new Uint8Array(nCoarse);
    for (let i = 0; i < nCoarse; i++) {
      const idx = i * step * FLOATS_PER_SAMPLE;
      this.coarseXZ[i * 3] = samples[idx];
      this.coarseXZ[i * 3 + 1] = samples[idx + 2];
      this.coarseXZ[i * 3 + 2] = samples[idx + 1];
      this.coarseBridge[i] = samples[idx + 12] > 0.4 ? 1 : 0;
    }
  }

  public wrapS(s: number): number {
    const L = this.totalLength;
    const r = s % L;
    return r < 0 ? r + L : r;
  }

  public sampleRoad(sRaw: number): TrackSample {
    const s = this.wrapS(sRaw);
    const f = s / this.spacing;
    const i0 = Math.floor(f) % this.count;
    const i1 = (i0 + 1) % this.count;
    const t = f - Math.floor(f);
    const o0 = i0 * FLOATS_PER_SAMPLE;
    const o1 = i1 * FLOATS_PER_SAMPLE;
    const d = this.samples;

    const lerp = (k: number) => d[o0 + k] + (d[o1 + k] - d[o0 + k]) * t;

    const txRaw = lerp(3);
    const tyRaw = lerp(4);
    const tzRaw = lerp(5);
    const tLen = Math.hypot(txRaw, tyRaw, tzRaw) || 1;
    const tx = txRaw / tLen;
    const ty = tyRaw / tLen;
    const tz = tzRaw / tLen;

    const rxRaw = lerp(6);
    const rzRaw = lerp(7);
    const rLen = Math.hypot(rxRaw, rzRaw) || 1;
    const rx = rxRaw / rLen;
    const rz = rzRaw / rLen;

    const y = lerp(1);
    const packed = Math.round(t < 0.5 ? d[o0 + 15] : d[o1 + 15]);
    const catchFenceL = (packed & 15) / 15;
    const catchFenceR = ((packed >> 4) & 15) / 15;
    const graffiti = ((packed >> 8) & 15) / 15;
    const sectionIdx = (packed >> 12) & 255;

    return {
      s,
      pos: { x: lerp(0), y, z: lerp(2) },
      tangent: { x: tx, y: ty, z: tz },
      right: { x: rx, y: 0, z: rz },
      halfWidth: lerp(8),
      curvature: lerp(9),
      slope: ty,
      bank: lerp(10),
      karussell: lerp(11),
      bridge: lerp(12),
      kerbL: lerp(13),
      kerbR: lerp(14),
      catchFenceL,
      catchFenceR,
      graffiti,
      sectionIdx,
      elevationM: y + this.baseEle,
      biome: 0.65,
    };
  }

  /**
   * Exact banked + crowned road surface elevation, including the iconic steeply-banked
   * concrete slab bowl of the Caracciola-Karussell (~17.5°) & Mini-Karussell (~11.5°).
   */
  public roadElevationAt(sample: TrackSample, lateral: number): number {
    const hw = Math.max(3.0, sample.halfWidth);
    const latNorm = clamp(lateral / hw, -1.2, 1.2);
    const crown = 0.045 * (1 - latNorm * latNorm);
    let y = sample.pos.y + Math.sin(sample.bank) * lateral + crown;

    if (sample.karussell > 0.005) {
      const k = sample.karussell;
      // Both Karussell corners are LEFT-hand turns (negative curvature), inside is lateral < 0.
      const insideSign = sample.curvature <= 0 ? -1 : 1;
      const splitLat = -insideSign * 0.55; // inner bowl reaches ~0.55m past centerline
      const bowlDist = (lateral - splitLat) * insideSign;
      // 0.30 rad (~17.2°) for Caracciola-Karussell (k=1.0), scales down smoothly for Mini-Karussell (k=0.72)
      const bowlAngle = 0.30 * k;
      if (bowlDist > 0) {
        // Inner concrete bowl drops sharply below the flat outer tarmac rim
        const drop = Math.tan(bowlAngle) * bowlDist;
        const gutter = smoothstep(0.0, 0.35, bowlDist) * 0.14 * k;
        y += 0.38 * k - drop - gutter;
      } else {
        // Outer tarmac apron gently flattens into the exit rim
        const outBlend = smoothstep(0, 1.8, -bowlDist);
        y += (0.38 - outBlend * 0.16) * k;
      }
    }

    return y;
  }

  /** Effective local roll angle (radians) for vehicle chassis alignment, incl. Karussell bowl! */
  public roadRollAt(sample: TrackSample, lateral: number): number {
    const eps = 0.45;
    const yL = this.roadElevationAt(sample, lateral - eps);
    const yR = this.roadElevationAt(sample, lateral + eps);
    // In vehicle local coords (+X right), right higher than left => positive roll around forward -Z
    return Math.atan2(yR - yL, eps * 2);
  }

  /** Smooth bilinear Eifel DEM terrain height (+ gentle procedural horizon beyond 7.6km). */
  public sampleDemHeight(wx: number, wz: number): number {
    const res = this.demRes;
    const u = (wx - this.demOriginX) / this.demSizeM;
    const v = (wz - this.demOriginZ) / this.demSizeM;

    const fu = clamp(u, 0, 1) * (res - 1);
    const fv = clamp(v, 0, 1) * (res - 1);
    const x0 = Math.min(res - 2, Math.floor(fu));
    const z0 = Math.min(res - 2, Math.floor(fv));
    const tx = fu - x0;
    const tz = fv - z0;

    const d = this.dem;
    const v00 = d[z0 * res + x0];
    const v10 = d[z0 * res + x0 + 1];
    const v01 = d[(z0 + 1) * res + x0];
    const v11 = d[(z0 + 1) * res + x0 + 1];
    let h = (v00 * (1 - tx) + v10 * tx) * (1 - tz) + (v01 * (1 - tx) + v11 * tx) * tz;

    // Outside the 7.6 km square DEM, smoothly roll off into surrounding Eifel ridges
    const edgeDist = Math.max(Math.abs(u - 0.5) - 0.5, Math.abs(v - 0.5) - 0.5, 0) * this.demSizeM;
    if (edgeDist > 0) {
      const n = fbm2D(wx * 0.00045 + 3.1, wz * 0.00045 - 1.7, 3);
      const ridge = (n - 0.35) * 185.0;
      const blend = smoothstep(0, 1800, edgeDist);
      h += ridge * blend - smoothstep(1800, 6500, edgeDist) * 35;
    }

    return h;
  }

  /** Bilinear [0..1] RGBA OSM landcover lookup at world XZ (conifer, deciduous, bush, grassClass). */
  public sampleLandcover(wx: number, wz: number): LandcoverSample {
    const res = this.demRes;
    const u = (wx - this.demOriginX) / this.demSizeM;
    const v = (wz - this.demOriginZ) / this.demSizeM;
    if (u < 0 || u > 1 || v < 0 || v > 1) {
      const n = fbm2D(wx * 0.002, wz * 0.002, 2);
      return {
        conifer: n > 0.42 ? 0.78 : 0.12,
        deciduous: n > 0.36 ? 0.52 : 0.08,
        bush: 0.18,
        grassClass: n > 0.42 ? 0.24 : 0.59,
      };
    }
    const fu = u * (res - 1);
    const fv = v * (res - 1);
    const x0 = Math.min(res - 2, Math.floor(fu));
    const z0 = Math.min(res - 2, Math.floor(fv));
    const tx = fu - x0;
    const tz = fv - z0;
    const lc = this.landcover;
    const ch = (c: number) => {
      const v00 = lc[(z0 * res + x0) * 4 + c] / 255;
      const v10 = lc[(z0 * res + x0 + 1) * 4 + c] / 255;
      const v01 = lc[((z0 + 1) * res + x0) * 4 + c] / 255;
      const v11 = lc[((z0 + 1) * res + x0 + 1) * 4 + c] / 255;
      return (v00 * (1 - tx) + v10 * tx) * (1 - tz) + (v01 * (1 - tx) + v11 * tx) * tz;
    };
    return {
      conifer: ch(0),
      deciduous: ch(1),
      bush: ch(2),
      grassClass: ch(3),
    };
  }

  /** Bilinear [0..1] OSM forest density lookup at world XZ. */
  public sampleForestDensity(wx: number, wz: number): number {
    const res = this.demRes;
    const u = (wx - this.demOriginX) / this.demSizeM;
    const v = (wz - this.demOriginZ) / this.demSizeM;
    if (u < 0 || u > 1 || v < 0 || v > 1) {
      // Gentle woods outside the mapped core
      return fbm2D(wx * 0.002, wz * 0.002, 2) > 0.42 ? 0.8 : 0.2;
    }
    const fu = u * (res - 1);
    const fv = v * (res - 1);
    const x0 = Math.min(res - 2, Math.floor(fu));
    const z0 = Math.min(res - 2, Math.floor(fv));
    const tx = fu - x0;
    const tz = fv - z0;
    const m = this.forestMask;
    const v00 = m[z0 * res + x0] / 255;
    const v10 = m[z0 * res + x0 + 1] / 255;
    const v01 = m[(z0 + 1) * res + x0] / 255;
    const v11 = m[(z0 + 1) * res + x0 + 1] / 255;
    return (v00 * (1 - tx) + v10 * tx) * (1 - tz) + (v01 * (1 - tx) + v11 * tx) * tz;
  }

  /** Minimum horizontal distance from (wx, wz) to track centerline, plus nearest bridge flag. */
  public distanceToTrack(wx: number, wz: number): { dist: number; bridge: boolean; y: number } {
    const c = this.coarseXZ;
    const n = this.coarseBridge.length;
    let bestD2 = Infinity;
    let bestIdx = 0;
    for (let i = 0; i < n; i++) {
      const dx = wx - c[i * 3];
      const dz = wz - c[i * 3 + 1];
      const d2 = dx * dx + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = i;
      }
    }
    return {
      dist: Math.sqrt(bestD2),
      bridge: this.coarseBridge[bestIdx] === 1,
      y: c[bestIdx * 3 + 2],
    };
  }

  /**
   * Roadside terrain skirt elevation blending cleanly from the exact banked kerb/asphalt edge
   * into the real EU-DEM 25m Eifel topography over [10 m .. 44 m] lateral distance.
   */
  public terrainHeightAtRoad(s: number, lateral: number, wx: number, wz: number): number {
    const sample = this.sampleRoad(s);
    const hw = sample.halfWidth;
    const absLat = Math.abs(lateral);
    const demY = this.sampleDemHeight(wx, wz);

    // Bridge spans stay raised cleanly above the crossing valley/road
    if (sample.bridge > 0.35) {
      const drop = smoothstep(hw + 0.5, hw + 10.0, absLat);
      return Math.min(demY - 0.3, sample.pos.y - 6.5 * drop - 0.45);
    }

    const edgeLat = Math.sign(lateral || 1) * Math.min(absLat, hw);
    const roadEdgeY = this.roadElevationAt(sample, edgeLat);
    if (absLat <= hw + 0.1) {
      return roadEdgeY - 0.12;
    }

    const vergeDist = absLat - hw;
    // Slight natural embankment rise/fall right behind the Armco barrier
    const blendToDem = smoothstep(5.5, 40.0, vergeDist);
    const micro = (fbm2D(wx * 0.045, wz * 0.045, 2) - 0.5) * 0.65 * smoothstep(2.0, 12.0, vergeDist);
    const vergeY = roadEdgeY - 0.06 + smoothstep(0.0, 3.0, vergeDist) * 0.18;
    return vergeY * (1 - blendToDem) + demY * blendToDem + micro;
  }

  public getSectionAt(s: number): TrackSectionMeta {
    const w = this.wrapS(s);
    for (const st of this.meta.sections) {
      if (st.sStart <= st.sEnd) {
        if (w >= st.sStart && w <= st.sEnd) return st;
      } else if (w >= st.sStart || w <= st.sEnd) {
        return st;
      }
    }
    // Fallback to nearest section midpoint around the closed loop
    let best = this.meta.sections[0];
    let bestDist = Infinity;
    for (const st of this.meta.sections) {
      const raw = Math.abs(w - st.sMid);
      const d = Math.min(raw, this.totalLength - raw);
      if (d < bestDist) {
        bestDist = d;
        best = st;
      }
    }
    return best;
  }

  public findSectionByName(query: string): TrackSectionMeta | undefined {
    const q = query.toLowerCase().trim();
    return (
      this.meta.sections.find((sec) => sec.name.toLowerCase() === q) ||
      this.meta.sections.find((sec) => sec.name.toLowerCase().includes(q))
    );
  }
}

let activeTrack: NordschleifeTrack | null = null;

export function setActiveTrack(track: NordschleifeTrack): void {
  activeTrack = track;
}

export function getActiveTrack(): NordschleifeTrack {
  if (!activeTrack) {
    throw new Error('NordschleifeTrack not initialized yet — call loadNordschleifeData() first.');
  }
  return activeTrack;
}

export async function loadNordschleifeData(
  onProgress?: (pct: number, label: string) => void,
): Promise<NordschleifeTrack> {
  onProgress?.(5, 'Loading Nürburgring Nordschleife GPS, elevation & OSM landcover…');
  const [metaResp, samplesResp, demResp, forestResp, landcoverResp, worldResp] = await Promise.all([
    fetch('/assets/track/track_meta.json'),
    fetch('/assets/track/track_samples.bin'),
    fetch('/assets/track/eifel_dem.bin'),
    fetch('/assets/track/forest_mask.bin'),
    fetch('/assets/track/landcover_map.bin'),
    fetch('/assets/track/nurburgring_world.json'),
  ]);

  if (!metaResp.ok || !samplesResp.ok || !demResp.ok || !forestResp.ok || !landcoverResp.ok || !worldResp.ok) {
    throw new Error('Failed to fetch baked Nürburgring track assets under /assets/track/');
  }

  const [meta, samplesBuf, demBuf, forestBuf, landcoverBuf, world] = await Promise.all([
    metaResp.json() as Promise<TrackMeta>,
    samplesResp.arrayBuffer(),
    demResp.arrayBuffer(),
    forestResp.arrayBuffer(),
    landcoverResp.arrayBuffer(),
    worldResp.json() as Promise<WorldLandmarkData>,
  ]);

  const track = new NordschleifeTrack(
    meta,
    new Float32Array(samplesBuf),
    new Float32Array(demBuf),
    new Uint8Array(forestBuf),
    new Uint8Array(landcoverBuf),
    world,
  );
  setActiveTrack(track);
  return track;
}
