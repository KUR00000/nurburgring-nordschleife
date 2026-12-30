import * as THREE from 'three/webgpu';
import {
  clamp,
  cos,
  dot,
  float,
  max,
  mix,
  pow,
  sin,
  smoothstep,
  uniform,
  vec2,
  vec3,
} from 'three/tsl';

/**
 * Shared global TSL uniforms for the Golden Hour world.
 * Updated once per frame (`windTime`) so terrain, 4-strain textured grass,
 * foliage, sunbeams, fog, dust motes, and Dolomite alpenglow stay 100% locked.
 */
export const windTime = uniform(0);
// Damp-after-rain mirror-sheen default (toggleable via R: Damp 0.72 / Wet 1.0 / Dry 0.0)
export const roadWetness = uniform(0.72);
// Shared live vehicle world position for GPU grass bending around the car/camera
export const vehiclePosUniform = uniform(new THREE.Vector3(0, 0, 0));
// Live vehicle world velocity (m/s), speed scalar, and brake intensity (0..1)
export const vehicleVelUniform = uniform(new THREE.Vector3(0, 0, -1));
export const vehicleSpeedUniform = uniform(0.0);
export const vehicleBrakeUniform = uniform(0.0);
// Dynamic Eifel weather rain intensity (0.0 = clear, 0.45 = drizzle, 0.95 = storm)
export const rainIntensityUniform = uniform(0.0);
// Dynamic shallow-water ripple heightfield world XZ center & span (m)
export const trackDynOriginUniform = uniform(new THREE.Vector2(0, 0));
export const trackDynSizeUniform = uniform(36.0);
// Total arc-length of active Nordschleife loop (m) for spline-locked track evolution UVs
export const trackTotalLenUniform = uniform(20776.8);
// 0.0 = Overcast Autumn Eifel (matches reference photo), 1.0 = Golden Hour
export const overcastMixUniform = uniform(1.0);
// Soft diffused overcast sky direction (high angle avoids horizon glare blowout)
export const GOLDEN_SUN_OFFSET = new THREE.Vector3(-95, 138, -78);
export const sunDirUniform = uniform(GOLDEN_SUN_OFFSET.clone().normalize());

/**
 * Aerodynamic slipstream / wake downwash field trailing behind the moving GT3 car.
 * Returns a world-space XZ+Y displacement vector that pushes roadside grass, ferns,
 * and low overhanging tree branches radially outward & backward as you blast past!
 */
export function aeroSlipstreamPush(
  worldPos: THREE.Node<'vec3'>,
  strength: number,
): THREE.Node<'vec3'> {
  const relXZ = worldPos.xz.sub(vehiclePosUniform.xz);
  const velXZ = vec2(vehicleVelUniform.x, vehicleVelUniform.z);
  const velLen = velXZ.length().max(0.001);
  const fwdXZ = velXZ.div(velLen);
  const rightXZ = vec2(fwdXZ.y.negate(), fwdXZ.x);

  // Positive `along` is behind the car (wake zone 0..14m trailing behind)
  const along = dot(relXZ, fwdXZ.negate());
  const lateral = dot(relXZ, rightXZ);
  const heightAtten = float(1.0).sub(smoothstep(float(1.5), float(7.5), worldPos.y.sub(vehiclePosUniform.y).abs()));

  const wakeMask = smoothstep(float(-2.0), float(0.8), along)
    .mul(float(1.0).sub(smoothstep(float(2.5), float(14.0), along)));
  const coneHalfW = float(2.0).add(max(float(0.0), along).mul(0.28));
  const radialMask = float(1.0).sub(smoothstep(float(0.5), coneHalfW, lateral.abs()));

  const speedFactor = clamp(vehicleSpeedUniform.div(55.0), float(0.0), float(1.4));
  const speedSq = pow(speedFactor, float(1.75));
  const sideSign = lateral.greaterThanEqual(0.0).select(float(1.0), float(-1.0));
  const flutter = sin(windTime.mul(18.0).add(along.mul(1.8)).add(lateral.mul(2.1))).mul(0.32).add(0.85);

  const mag = wakeMask.mul(radialMask).mul(heightAtten).mul(speedSq).mul(flutter).mul(float(strength));
  const pushXZ = rightXZ.mul(sideSign.mul(0.72)).add(fwdXZ.mul(0.45)).mul(mag);
  return vec3(pushXZ.x, mag.mul(-0.28), pushXZ.y);
}

/**
 * Slow-drifting 2-octave TSL cloud shadow field (`0.78`–`1.0`) synchronized with
 * `windTime` so volumetric clouds cast moving sunlight breaks across road, meadow & peaks.
 */
export function cloudShadowMask(worldXZ: THREE.Node<'vec2'>): THREE.Node<'float'> {
  const drift1 = worldXZ.mul(0.0042).add(vec3(windTime.mul(0.012), windTime.mul(0.005), float(0.0)).xy);
  const drift2 = worldXZ.mul(0.0091).sub(vec3(windTime.mul(0.008), windTime.mul(-0.007), float(0.0)).xy);
  const c1 = sin(drift1.x.add(cos(drift1.y.mul(1.18)))).mul(0.5).add(0.5);
  const c2 = cos(drift2.x.mul(1.07).sub(sin(drift2.y))).mul(0.5).add(0.5);
  const density = c1.mul(0.65).add(c2.mul(0.35));
  return mix(float(1.0), float(0.78), smoothstep(float(0.52), float(0.86), density));
}

/**
 * Shared world-space Golden Hour alpine meadow color field (`xz` in world meters).
 * Coupled across both the terrain shader AND the 4-strain HDR grass field so
 * blades blend seamlessly into the sunlit hillside carpet.
 */
export function grassTone(xz: THREE.Node<'vec2'>) {
  const w1 = sin(xz.x.mul(0.041).add(xz.y.mul(0.028)))
    .mul(cos(xz.y.mul(0.036).sub(xz.x.mul(0.021))))
    .mul(0.5)
    .add(0.5);
  const w2 = sin(xz.x.mul(0.118).sub(xz.y.mul(0.094))).mul(0.5).add(0.5);
  const w3 = cos(xz.x.mul(0.27).add(xz.y.mul(0.21))).mul(0.5).add(0.5);

  // Calibrated in linear HDR space for rich moody overcast Eifel Nürburgring:
  // lush deep emerald-moss in shade, vibrant clover green on mowed verges, subtle olive herbs
  const shadeOlive = vec3(0.022, 0.068, 0.016);
  const sunlitGreen = vec3(0.062, 0.138, 0.026);
  const dryHerb = vec3(0.095, 0.118, 0.032);

  const base = mix(shadeOlive, sunlitGreen, smoothstep(float(0.18), float(0.84), w1));
  return mix(base, dryHerb, smoothstep(float(0.55), float(0.95), w2).mul(0.24).add(w3.mul(0.06)));
}

/**
 * Shared rolling gust + fine flutter wind wave driven by `windTime`.
 */
export function meadowWave(xz: THREE.Node<'vec2'>, seed: THREE.Node<'float'>) {
  const gust = sin(
    windTime.mul(1.38).add(xz.x.mul(0.19)).add(xz.y.mul(0.14)).add(seed.mul(2.7)),
  );
  const flutter = sin(
    windTime.mul(3.2).add(xz.x.mul(0.61)).sub(xz.y.mul(0.47)).add(seed.mul(5.3)),
  ).mul(0.34);
  return gust.add(flutter);
}
