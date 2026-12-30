import * as THREE from 'three/webgpu';
import type { NordschleifeTrack } from '../road/nordschleife';
import {
  rainIntensityUniform,
  roadWetness,
  trackDynOriginUniform,
  trackDynSizeUniform,
  trackTotalLenUniform,
} from './tslShared';

const RIPPLE_GRID = 128; // 36m / 128 = 0.28 m/texel
const RIPPLE_SPAN_M = 36.0;
const EVO_W = 1024; // ~20m per texel around 20.8 km Nordschleife
const EVO_H = 64;   // lateral -1..+1 across asphalt width

/**
 * Interactive wet-track physics surface combining:
 *  - Feature #6: 2D Damped Wave-Equation Shallow-Water Puddle Ripple Grid (`rippleTexture`)
 *    scrolling cleanly in world space around the BMW M4, injecting wheel splash rings & raindrops.
 *  - Feature #8: Persistent Spline-Locked Track Evolution Buffer (`evolutionTexture`)
 *    recording the live drying racing groove (R), braking/cornering rubber skid marks (G),
 *    and transient tire thermal heat trail (B).
 *
 * Uses `UnsignedByteType` (centered at 128 = 0.5) so linear filtering works identically
 * on BOTH WebGPU AND WebGL2 fallback without float-filter extension requirements.
 */
export class DynamicTrackSurface {
  public readonly rippleTexture: THREE.DataTexture;
  public readonly evolutionTexture: THREE.DataTexture;

  private readonly hCurr = new Float32Array(RIPPLE_GRID * RIPPLE_GRID);
  private readonly hPrev = new Float32Array(RIPPLE_GRID * RIPPLE_GRID);
  private readonly hNext = new Float32Array(RIPPLE_GRID * RIPPLE_GRID);
  private readonly foam = new Float32Array(RIPPLE_GRID * RIPPLE_GRID);
  private readonly rippleBytes = new Uint8Array(RIPPLE_GRID * RIPPLE_GRID * 4);
  private readonly evoBytes = new Uint8Array(EVO_W * EVO_H * 4);

  private originCellX = 0;
  private originCellZ = 0;
  private initialized = false;
  private rainAccum = 0;
  private dryTimer = 0;
  private prevS = Number.NaN;
  private seed = 9137;

  constructor(totalLengthM: number) {
    trackDynSizeUniform.value = RIPPLE_SPAN_M;
    trackTotalLenUniform.value = totalLengthM;

    for (let i = 0; i < RIPPLE_GRID * RIPPLE_GRID; i++) {
      this.rippleBytes[i * 4] = 128;
      this.rippleBytes[i * 4 + 1] = 128;
      this.rippleBytes[i * 4 + 2] = 128;
      this.rippleBytes[i * 4 + 3] = 0;
    }

    this.rippleTexture = new THREE.DataTexture(
      this.rippleBytes,
      RIPPLE_GRID,
      RIPPLE_GRID,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    this.rippleTexture.magFilter = THREE.LinearFilter;
    this.rippleTexture.minFilter = THREE.LinearFilter;
    this.rippleTexture.wrapS = THREE.ClampToEdgeWrapping;
    this.rippleTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.rippleTexture.generateMipmaps = false;
    this.rippleTexture.needsUpdate = true;

    this.evolutionTexture = new THREE.DataTexture(
      this.evoBytes,
      EVO_W,
      EVO_H,
      THREE.RGBAFormat,
      THREE.UnsignedByteType,
    );
    this.evolutionTexture.magFilter = THREE.LinearFilter;
    this.evolutionTexture.minFilter = THREE.LinearFilter;
    this.evolutionTexture.wrapS = THREE.RepeatWrapping;
    this.evolutionTexture.wrapT = THREE.ClampToEdgeWrapping;
    this.evolutionTexture.generateMipmaps = false;
    this.evolutionTexture.needsUpdate = true;
  }

  private rand(): number {
    this.seed = (this.seed * 16807) % 2147483647;
    return (this.seed - 1) / 2147483646;
  }

  public reset(): void {
    this.hCurr.fill(0);
    this.hPrev.fill(0);
    this.hNext.fill(0);
    this.foam.fill(0);
    this.evoBytes.fill(0);
    this.evolutionTexture.needsUpdate = true;
    this.rippleTexture.needsUpdate = true;
    this.prevS = Number.NaN;
    this.initialized = false;
  }

  private shiftGrid(shiftX: number, shiftZ: number): void {
    if (Math.abs(shiftX) >= RIPPLE_GRID || Math.abs(shiftZ) >= RIPPLE_GRID) {
      this.hCurr.fill(0);
      this.hPrev.fill(0);
      this.foam.fill(0);
      return;
    }

    const srcCurr = this.hCurr.slice();
    const srcPrev = this.hPrev.slice();
    const srcFoam = this.foam.slice();
    this.hCurr.fill(0);
    this.hPrev.fill(0);
    this.foam.fill(0);

    for (let z = 0; z < RIPPLE_GRID; z++) {
      const sz = z + shiftZ;
      if (sz < 0 || sz >= RIPPLE_GRID) continue;
      for (let x = 0; x < RIPPLE_GRID; x++) {
        const sx = x + shiftX;
        if (sx < 0 || sx >= RIPPLE_GRID) continue;
        const dst = z * RIPPLE_GRID + x;
        const src = sz * RIPPLE_GRID + sx;
        this.hCurr[dst] = srcCurr[src];
        this.hPrev[dst] = srcPrev[src];
        this.foam[dst] = srcFoam[src];
      }
    }
  }

  private injectImpulse(worldX: number, worldZ: number, radiusM: number, strength: number, foamBoost = 0): void {
    const texelM = RIPPLE_SPAN_M / RIPPLE_GRID;
    const minX = this.originCellX * texelM - RIPPLE_SPAN_M * 0.5;
    const minZ = this.originCellZ * texelM - RIPPLE_SPAN_M * 0.5;
    const gx = (worldX - minX) / texelM;
    const gz = (worldZ - minZ) / texelM;
    const radPx = Math.max(1, Math.ceil(radiusM / texelM));

    const x0 = Math.max(1, Math.floor(gx - radPx));
    const x1 = Math.min(RIPPLE_GRID - 2, Math.ceil(gx + radPx));
    const z0 = Math.max(1, Math.floor(gz - radPx));
    const z1 = Math.min(RIPPLE_GRID - 2, Math.ceil(gz + radPx));

    for (let z = z0; z <= z1; z++) {
      for (let x = x0; x <= x1; x++) {
        const d = Math.hypot(x - gx, z - gz) * texelM;
        if (d <= radiusM) {
          const w = Math.cos((d / radiusM) * Math.PI * 0.5);
          const idx = z * RIPPLE_GRID + x;
          this.hCurr[idx] = Math.max(-1.2, Math.min(1.2, this.hCurr[idx] + strength * w));
          if (foamBoost > 0) {
            this.foam[idx] = Math.min(1.0, this.foam[idx] + foamBoost * w);
          }
        }
      }
    }
  }

  private stampEvolution(sNorm: number, latNorm: number, dryAdd: number, skidAdd: number, heatAdd: number): void {
    const u0 = ((sNorm % 1) + 1) % 1;
    const v0 = Math.max(0.02, Math.min(0.98, latNorm * 0.5 + 0.5));
    const tx = Math.floor(u0 * EVO_W) % EVO_W;
    const ty = Math.max(1, Math.min(EVO_H - 2, Math.floor(v0 * EVO_H)));

    for (let dy = -1; dy <= 1; dy++) {
      const w = dy === 0 ? 1.0 : 0.45;
      const y = ty + dy;
      if (y < 0 || y >= EVO_H) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const x = (tx + dx + EVO_W) % EVO_W;
        const wx = dx === 0 ? 1.0 : 0.6;
        const off = (y * EVO_W + x) * 4;
        const k = w * wx;
        if (dryAdd > 0) {
          this.evoBytes[off] = Math.min(255, this.evoBytes[off] + Math.round(dryAdd * k * 255));
        }
        if (skidAdd > 0) {
          this.evoBytes[off + 1] = Math.min(255, this.evoBytes[off + 1] + Math.round(skidAdd * k * 255));
        }
        if (heatAdd > 0) {
          this.evoBytes[off + 2] = Math.min(255, this.evoBytes[off + 2] + Math.round(heatAdd * k * 255));
        }
      }
    }
  }

  public update(
    dt: number,
    track: NordschleifeTrack,
    s: number,
    lateral: number,
    speed: number,
    brakeIntensity: number,
    curvature: number,
    carWorldPos: THREE.Vector3,
    wheelWorldPositions: THREE.Vector3[],
  ): void {
    const clampedDt = Math.max(0.001, Math.min(dt, 0.05));
    const texelM = RIPPLE_SPAN_M / RIPPLE_GRID;
    const targetCellX = Math.round(carWorldPos.x / texelM);
    const targetCellZ = Math.round(carWorldPos.z / texelM);

    if (!this.initialized) {
      this.originCellX = targetCellX;
      this.originCellZ = targetCellZ;
      this.initialized = true;
    } else if (targetCellX !== this.originCellX || targetCellZ !== this.originCellZ) {
      this.shiftGrid(targetCellX - this.originCellX, targetCellZ - this.originCellZ);
      this.originCellX = targetCellX;
      this.originCellZ = targetCellZ;
    }

    const originX = this.originCellX * texelM;
    const originZ = this.originCellZ * texelM;
    trackDynOriginUniform.value.set(originX, originZ);

    const wetness = roadWetness.value;
    const rain = rainIntensityUniform.value;

    // 1. Inject tire wake ripple rings at exact BMW M4 wheel contact patches
    if (wetness > 0.05 && speed > 1.2) {
      const tireAmp = Math.min(1.0, speed / 28.0) * wetness;
      for (let i = 0; i < wheelWorldPositions.length; i++) {
        const w = wheelWorldPositions[i];
        const isRear = i >= 2;
        this.injectImpulse(w.x, w.z, isRear ? 0.85 : 0.72, -0.42 * tireAmp, 0.34 * tireAmp);
      }
    }

    // 2. Inject falling raindrop splash rings scaled by active storm intensity
    if (rain > 0.04 && wetness > 0.02) {
      this.rainAccum += rain * 220 * clampedDt;
      const drops = Math.min(18, Math.floor(this.rainAccum));
      this.rainAccum -= drops;
      for (let d = 0; d < drops; d++) {
        const rx = originX + (this.rand() - 0.5) * (RIPPLE_SPAN_M - 3.0);
        const rz = originZ + (this.rand() - 0.5) * (RIPPLE_SPAN_M - 3.0);
        this.injectImpulse(rx, rz, 0.48, 0.35 * rain, 0.14 * rain);
      }
    }

    // 3. Step 2D damped wave equation (CFL-stable c² = 0.23)
    const c2 = 0.23;
    const damping = 0.945;
    for (let z = 1; z < RIPPLE_GRID - 1; z++) {
      const row = z * RIPPLE_GRID;
      for (let x = 1; x < RIPPLE_GRID - 1; x++) {
        const i = row + x;
        const lap =
          this.hCurr[i - 1] +
          this.hCurr[i + 1] +
          this.hCurr[i - RIPPLE_GRID] +
          this.hCurr[i + RIPPLE_GRID] -
          4.0 * this.hCurr[i];
        const next = (2.0 * this.hCurr[i] - this.hPrev[i] + c2 * lap) * damping;
        this.hNext[i] = Math.max(-1.2, Math.min(1.2, next));
        this.foam[i] *= 0.90;
      }
    }

    // Swap ring buffers cleanly without allocating
    this.hPrev.set(this.hCurr);
    this.hCurr.set(this.hNext);

    // 4. Pack height (R), gradient dH/dx (G), dH/dz (B), splash foam (A) into UnsignedByte RGBA
    for (let z = 1; z < RIPPLE_GRID - 1; z++) {
      const row = z * RIPPLE_GRID;
      for (let x = 1; x < RIPPLE_GRID - 1; x++) {
        const i = row + x;
        const h = this.hCurr[i];
        const dhx = (this.hCurr[i + 1] - this.hCurr[i - 1]) * 1.45;
        const dhz = (this.hCurr[i + RIPPLE_GRID] - this.hCurr[i - RIPPLE_GRID]) * 1.45;
        const o = i * 4;
        this.rippleBytes[o] = Math.max(0, Math.min(255, Math.round((h * 0.5 + 0.5) * 255)));
        this.rippleBytes[o + 1] = Math.max(0, Math.min(255, Math.round((dhx * 0.5 + 0.5) * 255)));
        this.rippleBytes[o + 2] = Math.max(0, Math.min(255, Math.round((dhz * 0.5 + 0.5) * 255)));
        this.rippleBytes[o + 3] = Math.max(0, Math.min(255, Math.round(this.foam[i] * 255)));
      }
    }
    this.rippleTexture.needsUpdate = true;

    // 5. Update persistent spline-locked track evolution (dry groove + rubber skid marks)
    let evoDirty = false;
    const sample = track.sampleRoad(s);
    const halfW = Math.max(3.5, sample.halfWidth);
    const trackHalf = 0.88; // BMW M4 half-track width in meters

    if (speed > 2.0) {
      const sNorm = track.wrapS(s) / track.totalLength;
      const latL = (lateral - trackHalf) / halfW;
      const latR = (lateral + trackHalf) / halfW;
      const latG = Math.abs(curvature) * speed * speed;
      const skidAmount =
        brakeIntensity > 0.25
          ? (brakeIntensity - 0.20) * 0.65
          : latG > 5.8
            ? Math.min(0.45, (latG - 5.8) * 0.08)
            : 0.0;
      const dryAmount = wetness > 0.05 ? Math.min(0.55, speed / 42.0) * 0.24 : 0.0;
      const heatAmount = Math.min(0.9, brakeIntensity * 0.75 + skidAmount * 0.6);

      // Fill segment smoothly between prevS and current s so fast jumps/high speeds don't leave gaps
      if (!Number.isNaN(this.prevS)) {
        let ds = s - this.prevS;
        if (ds < -track.totalLength * 0.5) ds += track.totalLength;
        if (ds > track.totalLength * 0.5) ds -= track.totalLength;
        const steps = Math.min(12, Math.max(1, Math.ceil(Math.abs(ds) / 10.0)));
        for (let k = 0; k < steps; k++) {
          const sk = this.prevS + (ds * (k + 1)) / steps;
          const sn = track.wrapS(sk) / track.totalLength;
          this.stampEvolution(sn, latL, dryAmount, skidAmount, heatAmount);
          this.stampEvolution(sn, latR, dryAmount, skidAmount, heatAmount);
        }
      } else {
        this.stampEvolution(sNorm, latL, dryAmount, skidAmount, heatAmount);
        this.stampEvolution(sNorm, latR, dryAmount, skidAmount, heatAmount);
      }
      evoDirty = true;
    }
    this.prevS = s;

    // Gradual rain refill on drying line + thermal fade (batched every ~0.18 s for speed)
    this.dryTimer += clampedDt;
    if (this.dryTimer >= 0.18) {
      this.dryTimer = 0;
      const refill = rain > 0.05 ? Math.max(1, Math.round(rain * 3)) : 0;
      for (let i = 0; i < EVO_W * EVO_H; i++) {
        const o = i * 4;
        if (refill > 0 && this.evoBytes[o] > 0) {
          this.evoBytes[o] = Math.max(0, this.evoBytes[o] - refill);
          evoDirty = true;
        }
        if (this.evoBytes[o + 2] > 0) {
          this.evoBytes[o + 2] = Math.max(0, this.evoBytes[o + 2] - 4);
          evoDirty = true;
        }
      }
    }

    if (evoDirty) {
      this.evolutionTexture.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.rippleTexture.dispose();
    this.evolutionTexture.dispose();
  }
}
