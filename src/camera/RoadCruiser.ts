import * as THREE from 'three/webgpu';
import { getActiveTrack, type TrackSample } from '../road/nordschleife';
import type { VehicleSlot } from '../world/VehicleSlot';

export type CameraMode = 'Chase' | 'Low Bumper' | 'Scenic Aerial' | 'Castle Overview';

const CAMERA_MODES: CameraMode[] = ['Chase', 'Low Bumper', 'Scenic Aerial', 'Castle Overview'];
const MAX_SPEED_MPS = 82.0; // ~295 km/h GT3 top speed on Döttinger Höhe

/**
 * Closed-loop Nürburgring Nordschleife cruiser & camera rig:
 *  - Full 20.8 km arc-length wrap-around with lap counting & lap timer
 *  - Smart sports-car Auto-Cruise that brakes smoothly for Karussell/Adenauer Forst/Wehrseifen
 *    and accelerates hard down Fuchsröhre & Döttinger Höhe
 *  - Authentic Karussell bowl chassis roll + camber banking
 *  - 4 camera modes including Castle Overview orbiting Burg Nürburg
 */
export class RoadCruiser {
  public s = 0;
  public lateral = 1.4;
  public speed = 28.0; // ~100 km/h flying start past T13
  public autoCruise = true;
  public cameraMode: CameraMode = 'Chase';
  public currentBiome = 0.65;
  public lapCount = 1;
  public lapTimeSec = 0;
  public bestLapSec: number | null = null;
  public lastSample!: TrackSample;

  // Live physics telemetry exposed for HeroGT3Car, DynamicTrackSurface & VehicleDynamicsVFX
  public brakeIntensity = 0.0;
  public brakeOverride: number | null = null;
  public steerAngle = 0.0;
  public yawRate = 0.0;
  public readonly worldVelocity = new THREE.Vector3(0, 0, -28);
  private prevSpeed = 28.0;
  private prevYaw = 0.0;

  private readonly keys = new Set<string>();
  private readonly vehicleSlot: VehicleSlot;
  private readonly vehiclePos = new THREE.Vector3();
  private readonly desiredCamPos = new THREE.Vector3();
  private readonly desiredLook = new THREE.Vector3();
  private readonly smoothCamPos = new THREE.Vector3();
  private readonly smoothLook = new THREE.Vector3();
  private camInitialized = false;
  private castleOrbitAngle = 0.55;
  private customCam: { pos: THREE.Vector3; look: THREE.Vector3 } | null = null;

  private onModeChange?: (mode: CameraMode) => void;

  constructor(vehicleSlot: VehicleSlot, onModeChange?: (mode: CameraMode) => void) {
    this.vehicleSlot = vehicleSlot;
    this.onModeChange = onModeChange;
    this.lastSample = getActiveTrack().sampleRoad(this.s);

    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
  }

  private handleKeyDown = (e: KeyboardEvent): void => {
    const code = e.code;
    this.keys.add(code);
    if (code === 'Space') {
      e.preventDefault();
      this.autoCruise = !this.autoCruise;
    } else if (code === 'KeyC') {
      this.customCam = null;
      const next = (CAMERA_MODES.indexOf(this.cameraMode) + 1) % CAMERA_MODES.length;
      this.cameraMode = CAMERA_MODES[next];
      this.onModeChange?.(this.cameraMode);
    }
  };

  private handleKeyUp = (e: KeyboardEvent): void => {
    this.keys.delete(e.code);
  };

  public jumpTo(s: number, lateral = 0.0): void {
    const track = getActiveTrack();
    this.customCam = null;
    this.s = track.wrapS(s);
    this.lateral = lateral;
    this.camInitialized = false;
    this.lastSample = track.sampleRoad(this.s);
  }

  public setCustomCamera(pos: THREE.Vector3, look: THREE.Vector3): void {
    this.customCam = { pos: pos.clone(), look: look.clone() };
    this.camInitialized = false;
  }

  public clearCustomCamera(): void {
    this.customCam = null;
    this.camInitialized = false;
  }

  private computeAutoCruiseSpeed(): number {
    const track = getActiveTrack();
    const sNow = track.sampleRoad(this.s);
    const s40 = track.sampleRoad(this.s + 42);
    const s95 = track.sampleRoad(this.s + 95);
    const s160 = track.sampleRoad(this.s + 160);
    const maxCurv = Math.max(
      Math.abs(sNow.curvature),
      Math.abs(s40.curvature),
      Math.abs(s95.curvature) * 0.85,
      Math.abs(s160.curvature) * 0.65,
    );
    if (sNow.karussell > 0.25 || s40.karussell > 0.35) return 22.0; // ~80 km/h in Karussell bowl
    // Lateral grip limit v = sqrt(a_lat / |k|), a_lat ≈ 11.5 m/s^2
    const safeV = Math.sqrt(11.5 / Math.max(0.0014, maxCurv));
    return Math.max(19.0, Math.min(68.0, safeV)); // 68 km/h..245 km/h
  }

  public update(dt: number, camera: THREE.PerspectiveCamera): THREE.Vector3 {
    const track = getActiveTrack();
    const clampedDt = Math.max(0, Math.min(dt, 0.05));

    const accel = this.keys.has('KeyW') || this.keys.has('ArrowUp');
    const brake = this.keys.has('KeyS') || this.keys.has('ArrowDown');
    const left = this.keys.has('KeyA') || this.keys.has('ArrowLeft');
    const right = this.keys.has('KeyD') || this.keys.has('ArrowRight');

    if (this.cameraMode !== 'Castle Overview' && !this.customCam) {
      if (accel) {
        this.autoCruise = false;
        this.speed = Math.min(MAX_SPEED_MPS, this.speed + 28 * clampedDt);
      } else if (brake) {
        this.autoCruise = false;
        this.speed = Math.max(0, this.speed - 42 * clampedDt);
      } else if (this.autoCruise) {
        const targetV = this.computeAutoCruiseSpeed();
        const rate = targetV < this.speed ? 4.2 : 1.4;
        this.speed += (targetV - this.speed) * (1 - Math.exp(-rate * clampedDt));
      } else {
        this.speed *= Math.exp(-0.22 * clampedDt);
      }

      const prevS = this.s;
      this.s = track.wrapS(this.s + this.speed * clampedDt);
      if (this.speed > 1.0) {
        this.lapTimeSec += clampedDt;
        if (prevS > track.totalLength * 0.85 && this.s < track.totalLength * 0.15) {
          if (this.lapTimeSec > 60 && (this.bestLapSec === null || this.lapTimeSec < this.bestLapSec)) {
            this.bestLapSec = this.lapTimeSec;
          }
          this.lapCount++;
          this.lapTimeSec = 0;
        }
      }
    }

    const here = track.sampleRoad(this.s);
    const ahead = track.sampleRoad(this.s + 26);
    this.lastSample = here;
    this.currentBiome = 0.65;

    const steerInput = (right ? 1 : 0) - (left ? 1 : 0);
    if (steerInput !== 0) {
      this.lateral += steerInput * 5.8 * clampedDt;
    } else if (this.autoCruise) {
      // Hugging the iconic inner concrete bowl inside Karussell!
      const targetLat = here.karussell > 0.25 ? -here.halfWidth * 0.45 : Math.max(-1.6, Math.min(1.6, -here.curvature * 140));
      this.lateral += (targetLat - this.lateral) * (1 - Math.exp(-2.8 * clampedDt));
    }

    const maxLat = Math.max(2.0, here.halfWidth - 0.85);
    this.lateral = Math.max(-maxLat, Math.min(maxLat, this.lateral));

    this.vehiclePos.set(
      here.pos.x + here.right.x * this.lateral,
      track.roadElevationAt(here, this.lateral) + 0.05,
      here.pos.z + here.right.z * this.lateral,
    );

    const yaw = Math.atan2(-here.tangent.x, -here.tangent.z);
    const pitch = Math.asin(Math.max(-0.5, Math.min(0.5, here.tangent.y)));
    const roll = track.roadRollAt(here, this.lateral);

    // Live brake, steering, yaw-rate & velocity telemetry for BMW M4 lights/brakes/spray/ripples
    const decel = clampedDt > 0.0005 ? (this.prevSpeed - this.speed) / clampedDt : 0;
    const autoBrake = Math.max(0, Math.min(1, (decel - 2.0) / 16.0));
    const rawBrake = this.brakeOverride !== null ? this.brakeOverride : brake ? 1.0 : autoBrake;
    this.brakeIntensity += (rawBrake - this.brakeIntensity) * (1 - Math.exp(-10.0 * Math.max(clampedDt, 0.016)));
    this.prevSpeed = this.speed;

    let dYaw = yaw - this.prevYaw;
    while (dYaw > Math.PI) dYaw -= Math.PI * 2;
    while (dYaw < -Math.PI) dYaw += Math.PI * 2;
    this.yawRate = clampedDt > 0.0005 ? dYaw / clampedDt : 0;
    this.prevYaw = yaw;

    const targetSteer = steerInput !== 0 ? steerInput * 0.34 : Math.max(-0.32, Math.min(0.32, -here.curvature * 24.0));
    this.steerAngle += (targetSteer - this.steerAngle) * (1 - Math.exp(-9.0 * Math.max(clampedDt, 0.016)));

    this.worldVelocity.set(
      here.tangent.x * this.speed,
      here.tangent.y * this.speed,
      here.tangent.z * this.speed,
    );

    this.vehicleSlot.syncTransform(this.vehiclePos, yaw, pitch, roll - steerInput * 0.03);
    this.vehicleSlot.bodyAnchor.visible = this.cameraMode !== 'Low Bumper';

    if (this.customCam) {
      camera.position.copy(this.customCam.pos);
      camera.lookAt(this.customCam.look);
      camera.fov = 52;
      camera.updateProjectionMatrix();
      return this.customCam.pos;
    }

    if (this.cameraMode === 'Castle Overview') {
      this.castleOrbitAngle += clampedDt * 0.12;
      const castle = track.world.castle;
      const baseY = track.sampleDemHeight(castle.x, castle.z);
      const r = 165;
      this.desiredCamPos.set(
        castle.x + Math.cos(this.castleOrbitAngle) * r,
        baseY + 52,
        castle.z + Math.sin(this.castleOrbitAngle) * r,
      );
      this.desiredLook.set(castle.x, baseY + 14, castle.z);
      camera.position.copy(this.desiredCamPos);
      camera.lookAt(this.desiredLook);
      if (Math.abs(camera.fov - 50) > 0.1) {
        camera.fov = 50;
        camera.updateProjectionMatrix();
      }
      return this.desiredCamPos;
    }

    let camBack = 7.8;
    let camHeight = 2.55;
    let targetFov = 58 + (this.speed / MAX_SPEED_MPS) * 11;
    if (this.cameraMode === 'Low Bumper') {
      camBack = 0.0;
      camHeight = 1.25;
      targetFov = 64 + (this.speed / MAX_SPEED_MPS) * 12;
    } else if (this.cameraMode === 'Scenic Aerial') {
      camBack = 24.0;
      camHeight = 14.0;
      targetFov = 54;
    }

    this.desiredCamPos.set(
      this.vehiclePos.x - here.tangent.x * camBack,
      this.vehiclePos.y + camHeight,
      this.vehiclePos.z - here.tangent.z * camBack,
    );
    this.desiredLook.set(
      ahead.pos.x + ahead.right.x * (this.lateral * 0.35),
      track.roadElevationAt(ahead, this.lateral * 0.35) + (this.cameraMode === 'Scenic Aerial' ? 1.5 : 2.15),
      ahead.pos.z + ahead.right.z * (this.lateral * 0.35),
    );

    if (!this.camInitialized) {
      this.smoothCamPos.copy(this.desiredCamPos);
      this.smoothLook.copy(this.desiredLook);
      this.camInitialized = true;
    } else {
      const followRate = 1 - Math.exp(-9.0 * clampedDt);
      this.smoothCamPos.lerp(this.desiredCamPos, followRate);
      this.smoothLook.lerp(this.desiredLook, followRate);
    }

    camera.position.copy(this.smoothCamPos);
    camera.lookAt(this.smoothLook);
    if (Math.abs(camera.fov - targetFov) > 0.05) {
      camera.fov += (targetFov - camera.fov) * (1 - Math.exp(-5.0 * clampedDt));
      camera.updateProjectionMatrix();
    }

    return this.vehiclePos;
  }

  public dispose(): void {
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
  }
}
