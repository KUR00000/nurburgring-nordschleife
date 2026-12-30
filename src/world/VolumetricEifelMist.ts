import * as THREE from 'three/webgpu';
import {
  clamp,
  cos,
  float,
  Fn,
  mix,
  sin,
  smoothstep,
  vec3,
} from 'three/tsl';
import { RaymarchingBox } from 'three/addons/tsl/utils/Raymarching.js';
import { rainIntensityUniform, windTime } from './tslShared';

/**
 * Feature #4b: 3D Volumetric Raymarched Eifel Valley Mist using r188's `RaymarchingBox`!
 * Camera-following misty air volume hugging low terrain hollows (Breidscheid, Fuchsröhre)
 * with animated drifting cloud density and overcast skylight scattering.
 */
export class VolumetricEifelMist {
  public readonly mesh: THREE.Mesh;
  private readonly geometry: THREE.BoxGeometry;
  private readonly material: THREE.MeshBasicNodeMaterial;

  constructor() {
    this.geometry = new THREE.BoxGeometry(1, 1, 1);
    this.material = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.BackSide,
    });

    const mistNode = Fn(() => {
      const accum = float(0.0).toVar();
      RaymarchingBox(14, ({ positionRay, stepSize }) => {
        // Soft normalized box fade so edges never slice sharply against terrain
        const edgeX = float(1.0).sub(smoothstep(float(0.32), float(0.50), positionRay.x.abs()));
        const edgeZ = float(1.0).sub(smoothstep(float(0.32), float(0.50), positionRay.z.abs()));
        const heightBand = float(1.0).sub(smoothstep(float(-0.28), float(0.45), positionRay.y));

        const p = positionRay.mul(vec3(5.2, 3.0, 5.2)).add(vec3(windTime.mul(0.06), float(0.0), windTime.mul(0.04)));
        const fbm = sin(p.x.add(cos(p.z.mul(1.3)))).mul(cos(p.z.sub(sin(p.x.mul(1.1))))).mul(0.5).add(0.5);
        const density = smoothstep(float(0.42), float(0.88), fbm)
          .mul(edgeX)
          .mul(edgeZ)
          .mul(heightBand)
          .mul(float(0.28).add(rainIntensityUniform.mul(0.45)));
        accum.addAssign(density.mul(stepSize).mul(1.15));
      });
      return clamp(accum, float(0.0), float(0.22));
    })();

    this.material.colorNode = mix(vec3(0.54, 0.61, 0.70), vec3(0.72, 0.78, 0.84), rainIntensityUniform);
    this.material.opacityNode = mistNode;

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.name = 'volumetric_eifel_mist_box';
    this.mesh.scale.set(280, 48, 280);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
  }

  public update(cameraPos: THREE.Vector3): void {
    this.mesh.position.set(cameraPos.x, cameraPos.y - 6.0, cameraPos.z);
  }

  public dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
