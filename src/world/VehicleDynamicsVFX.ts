import * as THREE from 'three/webgpu';
import {
  attribute,
  clamp,
  float,
  mix,
  pow,
  sin,
  smoothstep,
  uv,
  vec3,
} from 'three/tsl';
import { softParticles } from 'three/addons/tsl/utils/SoftParticles.js';
import type { NordschleifeTrack } from '../road/nordschleife';
import { roadWetness, windTime } from './tslShared';

const MAX_SPRAY = 900;
const MAX_DEBRIS = 320;

interface SprayState {
  active: boolean;
  px: number; py: number; pz: number;
  vx: number; vy: number; vz: number;
  age: number;
  life: number;
  size: number;
  rot: number;
  side: number; // -1 left vortex, +1 right vortex
  isRear: boolean;
}

interface DebrisState {
  active: boolean;
  px: number; py: number; pz: number;
  vx: number; vy: number; vz: number;
  rx: number; ry: number; rz: number;
  vrx: number; vry: number; vrz: number;
  age: number;
  life: number;
  size: number;
  kind: number; // 0 = autumn leaf gold, 1 = russet leaf, 2 = gravel chip, 3 = rubber marble
}

/**
 * Car-driven dynamic physics VFX anchored to the real BMW M4 Red-Eyes wheel positions:
 *  - Feature #5: Tire-Wake Water Spray & Dual Counter-Rotating Rear-Diffuser Vortex Rooster Tails
 *    (OIT-friendly `NormalBlending`, `depthWrite: false`, and r188 `softParticles` depth feathering!)
 *  - Feature #7: Slipstream Autumn Leaf, Gravel & Tire-Marble Kick-Up
 *    (sucked upward off shoulders/kerbs into the low-pressure wake with 3D tumbling & tarmac bounce!)
 */
export class VehicleDynamicsVFX {
  public readonly group = new THREE.Group();
  public readonly sprayMesh: THREE.InstancedMesh;
  public readonly debrisMesh: THREE.InstancedMesh;

  private readonly sprayMat: THREE.MeshBasicNodeMaterial;
  private readonly debrisMat: THREE.MeshStandardNodeMaterial;
  private readonly sprayStates: SprayState[] = [];
  private readonly debrisStates: DebrisState[] = [];
  private readonly sprayAlphaData = new Float32Array(MAX_SPRAY);
  private readonly sprayAlphaAttr: THREE.InstancedBufferAttribute;
  private readonly debrisKindData = new Float32Array(MAX_DEBRIS);
  private readonly debrisKindAttr: THREE.InstancedBufferAttribute;

  private readonly dummy = new THREE.Object3D();
  private readonly quat = new THREE.Quaternion();
  private readonly up = new THREE.Vector3(0, 1, 0);
  private readonly camLook = new THREE.Vector3();
  private sprayCursor = 0;
  private debrisCursor = 0;
  private sprayAccum = 0;
  private debrisAccum = 0;
  private seed = 42421;

  constructor(prePassDepth: THREE.Node<'float'> | null) {
    this.group.name = 'vehicle_dynamics_vfx';

    // --- 1. Tire-Wake Water Spray Billboards (OIT NormalBlending + r188 SoftParticles!) ---
    const sprayGeo = new THREE.PlaneGeometry(1, 1);
    this.sprayAlphaAttr = new THREE.InstancedBufferAttribute(this.sprayAlphaData, 1);
    sprayGeo.setAttribute('aSprayAlpha', this.sprayAlphaAttr);

    const aSprayAlpha = attribute('aSprayAlpha', 'float');
    const sUv = uv();
    const centered = sUv.sub(0.5).mul(2.0);
    const rad = centered.length();
    const swirl = sin(sUv.x.mul(14.0).add(windTime.mul(4.0))).mul(sin(sUv.y.mul(12.0))).mul(0.18).add(0.85);
    const puffMask = pow(clamp(float(1.0).sub(rad), float(0.0), float(1.0)), float(1.65)).mul(swirl);
    const baseOpacity = puffMask.mul(aSprayAlpha).clamp(0.0, 0.72);

    this.sprayMat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.DoubleSide,
    });
    this.sprayMat.colorNode = mix(vec3(0.70, 0.76, 0.84), vec3(0.92, 0.95, 1.0), puffMask);
    this.sprayMat.opacityNode = prePassDepth
      ? softParticles({
          opacity: baseOpacity,
          distance: 1.45,
          contrast: 1.8,
          viewportDepth: prePassDepth,
        })
      : baseOpacity;

    this.sprayMesh = new THREE.InstancedMesh(sprayGeo, this.sprayMat, MAX_SPRAY);
    this.sprayMesh.frustumCulled = false;
    this.sprayMesh.renderOrder = 4;

    // --- 2. Slipstream Tumbling Autumn Leaves, Shoulder Gravel & Rubber Marbles ---
    const debrisGeo = new THREE.BoxGeometry(0.14, 0.025, 0.10);
    this.debrisKindAttr = new THREE.InstancedBufferAttribute(this.debrisKindData, 1);
    debrisGeo.setAttribute('aDebrisKind', this.debrisKindAttr);

    const aKind = attribute('aDebrisKind', 'float');
    const leafGold = vec3(0.84, 0.56, 0.12);
    const leafRusset = vec3(0.68, 0.24, 0.08);
    const gravelGrey = vec3(0.38, 0.36, 0.34);
    const marbleBlack = vec3(0.09, 0.09, 0.10);
    const c01 = mix(leafGold, leafRusset, smoothstep(float(0.5), float(1.0), aKind));
    const c012 = mix(c01, gravelGrey, smoothstep(float(1.5), float(2.0), aKind));
    const finalDebrisCol = mix(c012, marbleBlack, smoothstep(float(2.5), float(3.0), aKind));

    this.debrisMat = new THREE.MeshStandardNodeMaterial({
      roughness: 0.65,
      metalness: 0.05,
    });
    this.debrisMat.colorNode = finalDebrisCol;

    this.debrisMesh = new THREE.InstancedMesh(debrisGeo, this.debrisMat, MAX_DEBRIS);
    this.debrisMesh.frustumCulled = false;
    this.debrisMesh.castShadow = false;
    this.debrisMesh.receiveShadow = true;

    for (let i = 0; i < MAX_SPRAY; i++) {
      this.sprayStates.push({
        active: false, px: 0, py: -999, pz: 0, vx: 0, vy: 0, vz: 0,
        age: 0, life: 1, size: 0.1, rot: 0, side: 1, isRear: true,
      });
      this.dummy.position.set(0, -999, 0);
      this.dummy.scale.set(0.001, 0.001, 0.001);
      this.dummy.updateMatrix();
      this.sprayMesh.setMatrixAt(i, this.dummy.matrix);
    }

    for (let i = 0; i < MAX_DEBRIS; i++) {
      this.debrisStates.push({
        active: false, px: 0, py: -999, pz: 0, vx: 0, vy: 0, vz: 0,
        rx: 0, ry: 0, rz: 0, vrx: 0, vry: 0, vrz: 0,
        age: 0, life: 1, size: 0.5, kind: 0,
      });
      this.debrisMesh.setMatrixAt(i, this.dummy.matrix);
    }

    this.sprayMesh.instanceMatrix.needsUpdate = true;
    this.debrisMesh.instanceMatrix.needsUpdate = true;
    this.group.add(this.sprayMesh, this.debrisMesh);
  }

  private rand(): number {
    this.seed = (this.seed * 16807) % 2147483647;
    return (this.seed - 1) / 2147483646;
  }

  public update(
    dt: number,
    camera: THREE.PerspectiveCamera,
    track: NordschleifeTrack,
    s: number,
    lateral: number,
    speed: number,
    yawRate: number,
    carWorldPos: THREE.Vector3,
    carForward: { x: number; y: number; z: number },
    carRight: { x: number; y: number; z: number },
    wheelPositions: THREE.Vector3[],
  ): void {
    const cDt = Math.max(0.001, Math.min(dt, 0.05));
    const wetness = roadWetness.value;
    const speedNorm = Math.min(1.5, speed / 42.0);

    // 1. Spawn dense dual-vortex tire-wake spray rooster tails from all 4 real BMW M4 wheels!
    if (wetness > 0.06 && speed > 5.0 && wheelPositions.length === 4) {
      const rate = (220 + speed * 9.5) * wetness;
      this.sprayAccum += rate * cDt;
      const toSpawn = Math.min(28, Math.floor(this.sprayAccum));
      this.sprayAccum -= toSpawn;

      for (let k = 0; k < toSpawn; k++) {
        const wIdx = this.rand() < 0.72 ? (this.rand() < 0.5 ? 2 : 3) : (this.rand() < 0.5 ? 0 : 1);
        const wp = wheelPositions[wIdx];
        const isRear = wIdx >= 2;
        const side = wIdx % 2 === 0 ? -1 : 1;
        const p = this.sprayStates[this.sprayCursor];
        this.sprayCursor = (this.sprayCursor + 1) % MAX_SPRAY;

        p.active = true;
        p.px = wp.x + (this.rand() - 0.5) * 0.30;
        p.py = wp.y - 0.14 + this.rand() * 0.25;
        p.pz = wp.z + (this.rand() - 0.5) * 0.30;

        // Kicked violently backward & slightly outward off the tire tread, then curled by diffuser vortices
        const backVel = speed * (isRear ? 0.28 : 0.18) + 2.2 + this.rand() * 4.5;
        const outVel = side * (0.6 + this.rand() * 1.8) - yawRate * 1.6;
        p.vx = -carForward.x * backVel + carRight.x * outVel;
        p.vy = (isRear ? 1.8 : 1.0) + speedNorm * (1.2 + this.rand() * 1.6);
        p.vz = -carForward.z * backVel + carRight.z * outVel;
        p.age = 0;
        p.life = (isRear ? 0.85 : 0.55) + this.rand() * 0.55;
        p.size = (isRear ? 0.72 : 0.48) + this.rand() * 0.45;
        p.rot = this.rand() * Math.PI * 2;
        p.side = side;
        p.isRear = isRear;
      }
    }

    // 2. Spawn slipstream autumn leaves, gravel chips & dark rubber marbles!
    if (speed > 10.0) {
      const sample = track.sampleRoad(s);
      const nearEdge = Math.max(0.2, Math.min(1.0, (Math.abs(lateral) + 1.5) / sample.halfWidth));
      const dRate = (18 + speed * 1.8) * (0.45 + nearEdge * 1.35);
      this.debrisAccum += dRate * cDt;
      const dSpawn = Math.min(10, Math.floor(this.debrisAccum));
      this.debrisAccum -= dSpawn;

      for (let k = 0; k < dSpawn; k++) {
        const d = this.debrisStates[this.debrisCursor];
        this.debrisCursor = (this.debrisCursor + 1) % MAX_DEBRIS;

        const side = this.rand() < 0.5 ? -1 : 1;
        const latOff = side * (1.2 + this.rand() * 2.6);
        const backOff = 1.6 + this.rand() * 2.2;
        d.active = true;
        d.px = carWorldPos.x - carForward.x * backOff + carRight.x * latOff;
        d.py = carWorldPos.y + 0.06 + this.rand() * 0.25;
        d.pz = carWorldPos.z - carForward.z * backOff + carRight.z * latOff;

        // Pulled inward into the low-pressure wake behind the BMW M4!
        const lift = 2.6 + speedNorm * (2.2 + this.rand() * 2.4);
        const pull = -side * (1.4 + this.rand() * 2.2);
        const drag = speed * (0.15 + this.rand() * 0.25);
        d.vx = carForward.x * drag + carRight.x * pull + (this.rand() - 0.5) * 1.6;
        d.vy = lift;
        d.vz = carForward.z * drag + carRight.z * pull + (this.rand() - 0.5) * 1.6;
        d.rx = this.rand() * 6; d.ry = this.rand() * 6; d.rz = this.rand() * 6;
        d.vrx = (this.rand() - 0.5) * 18;
        d.vry = (this.rand() - 0.5) * 18;
        d.vrz = (this.rand() - 0.5) * 18;
        d.age = 0;
        d.life = 1.1 + this.rand() * 0.9;
        const r = this.rand();
        d.kind = r < 0.34 ? 0 : r < 0.62 ? 1 : r < 0.84 ? 2 : 3;
        d.size = d.kind <= 1 ? 0.85 + this.rand() * 0.65 : 0.45 + this.rand() * 0.40;
      }
    }

    // 3. Step spray vortex physics & orient billboards toward camera
    camera.getWorldDirection(this.camLook);
    this.quat.copy(camera.quaternion);
    const roadBaseY = carWorldPos.y;

    for (let i = 0; i < MAX_SPRAY; i++) {
      const p = this.sprayStates[i];
      if (!p.active) {
        this.sprayAlphaData[i] = 0;
        continue;
      }
      p.age += cDt;
      if (p.age >= p.life) {
        p.active = false;
        this.sprayAlphaData[i] = 0;
        this.dummy.position.set(0, -999, 0);
        this.dummy.scale.set(0.001, 0.001, 0.001);
        this.dummy.updateMatrix();
        this.sprayMesh.setMatrixAt(i, this.dummy.matrix);
        continue;
      }

      // Dual counter-rotating vortex swirl pulling outer mist inward & upward behind diffuser
      const swirlStr = p.isRear ? 3.8 * speedNorm : 1.4 * speedNorm;
      const inPull = -p.side * swirlStr * (p.age < 0.45 ? 1.0 : -0.35);
      p.vx += carRight.x * inPull * cDt;
      p.vz += carRight.z * inPull * cDt;
      p.vy += (0.85 - 2.4 * p.age) * cDt;
      const drag = Math.exp(-2.8 * cDt);
      p.vx *= drag; p.vz *= drag;
      p.px += p.vx * cDt;
      p.py += p.vy * cDt;
      p.pz += p.vz * cDt;

      const t = p.age / p.life;
      const sNow = p.size * (0.65 + t * 2.85);
      const fadeIn = Math.min(1, t / 0.14);
      const fadeOut = Math.pow(1 - t, 1.5);
      this.sprayAlphaData[i] = fadeIn * fadeOut * (0.36 + 0.34 * wetness) * Math.min(1, speedNorm);

      this.dummy.position.set(p.px, Math.max(roadBaseY - 0.15, p.py), p.pz);
      this.dummy.quaternion.copy(this.quat);
      this.dummy.rotateZ(p.rot + p.age * p.side * 1.4);
      this.dummy.scale.set(sNow, sNow, 1);
      this.dummy.updateMatrix();
      this.sprayMesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.sprayMesh.instanceMatrix.needsUpdate = true;
    this.sprayAlphaAttr.needsUpdate = true;

    // 4. Step tumbling autumn leaves, gravel & marbles with tarmac bounce
    for (let i = 0; i < MAX_DEBRIS; i++) {
      const d = this.debrisStates[i];
      if (!d.active) continue;
      d.age += cDt;
      if (d.age >= d.life) {
        d.active = false;
        this.dummy.position.set(0, -999, 0);
        this.dummy.scale.set(0.001, 0.001, 0.001);
        this.dummy.updateMatrix();
        this.debrisMesh.setMatrixAt(i, this.dummy.matrix);
        continue;
      }

      const isLeaf = d.kind <= 1;
      const grav = isLeaf ? 3.2 : 9.8;
      d.vy -= grav * cDt;
      const airDrag = Math.exp((isLeaf ? -1.8 : -0.5) * cDt);
      d.vx *= airDrag; d.vz *= airDrag;
      if (isLeaf) {
        d.vx += Math.sin(d.age * 9.0 + i) * 1.4 * cDt;
      }
      d.px += d.vx * cDt;
      d.py += d.vy * cDt;
      d.pz += d.vz * cDt;

      // Ground bounce against track plane
      if (d.py < roadBaseY + 0.02) {
        d.py = roadBaseY + 0.02;
        d.vy = Math.abs(d.vy) * (isLeaf ? 0.25 : 0.42);
        d.vx *= 0.65;
        d.vz *= 0.65;
      }

      d.rx += d.vrx * cDt;
      d.ry += d.vry * cDt;
      d.rz += d.vrz * cDt;
      this.debrisKindData[i] = d.kind;

      this.dummy.position.set(d.px, d.py, d.pz);
      this.dummy.rotation.set(d.rx, d.ry, d.rz);
      const sc = d.size * (1.0 - Math.max(0, (d.age / d.life - 0.8) / 0.2));
      const sx = isLeaf ? sc * 1.25 : sc * 0.55;
      const sy = isLeaf ? sc * 0.55 : sc * 2.2;
      const sz = isLeaf ? sc * 1.1 : sc * 0.55;
      this.dummy.scale.set(sx, sy, sz);
      this.dummy.updateMatrix();
      this.debrisMesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.debrisMesh.instanceMatrix.needsUpdate = true;
    this.debrisKindAttr.needsUpdate = true;
    void this.up;
  }

  public dispose(): void {
    this.sprayMesh.geometry.dispose();
    this.sprayMat.dispose();
    this.debrisMesh.geometry.dispose();
    this.debrisMat.dispose();
  }
}
