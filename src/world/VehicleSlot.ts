import * as THREE from 'three/webgpu';

/**
 * Clean mount point for the real BMW M4 Red-Eyes GLB (`bmw_m4_redeyes_v3.glb`):
 *   - `bodyAnchor`: holds the loaded GLB rotated π around Y so nose points -Z forward
 *   - `wheelAnchors.{fl,fr,rl,rr}`: exact BMW M4 axle coordinates (track ~1.76m, wheelbase 2.84m)
 *     used by puddle ripples, tire-wake spray vortices, and dynamic skid marks.
 */
export class VehicleSlot {
  public readonly root = new THREE.Group();
  public readonly bodyAnchor = new THREE.Group();
  public readonly wheelAnchors: {
    fl: THREE.Group;
    fr: THREE.Group;
    rl: THREE.Group;
    rr: THREE.Group;
  };
  private readonly wheelOrder: THREE.Group[];

  constructor() {
    this.root.name = 'vehicle_slot';
    this.bodyAnchor.name = 'car_body_anchor';
    this.root.add(this.bodyAnchor);

    const makeWheel = (name: string, x: number, y: number, z: number): THREE.Group => {
      const g = new THREE.Group();
      g.name = name;
      g.position.set(x, y, z);
      this.root.add(g);
      return g;
    };

    // Exact BMW M4 Red-Eyes axle coordinates after rotation.y = Math.PI (-Z forward!)
    this.wheelAnchors = {
      fl: makeWheel('wheel_fl', -0.88, 0.33, -1.52),
      fr: makeWheel('wheel_fr', 0.88, 0.33, -1.52),
      rl: makeWheel('wheel_rl', -0.88, 0.33, 1.32),
      rr: makeWheel('wheel_rr', 0.88, 0.33, 1.32),
    };
    this.wheelOrder = [
      this.wheelAnchors.fl,
      this.wheelAnchors.fr,
      this.wheelAnchors.rl,
      this.wheelAnchors.rr,
    ];
  }

  public syncTransform(
    pos: THREE.Vector3,
    yaw: number,
    pitch: number,
    roll = 0,
  ): void {
    this.root.position.copy(pos);
    this.root.rotation.order = 'YXZ';
    this.root.rotation.set(pitch, yaw, roll);
    this.root.updateMatrixWorld(true);
  }

  public getWheelWorldPositions(out: THREE.Vector3[]): THREE.Vector3[] {
    for (let i = 0; i < 4; i++) {
      if (!out[i]) out[i] = new THREE.Vector3();
      this.wheelOrder[i].getWorldPosition(out[i]);
    }
    return out;
  }
}
