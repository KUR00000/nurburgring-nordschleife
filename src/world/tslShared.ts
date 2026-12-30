import * as THREE from 'three/webgpu';
import {
  abs,
  clamp,
  cos,
  dot,
  float,
  max,
  mix,
  pow,
  sin,
  smoothstep,
  texture,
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

/**
 * 4-Layer pure TSL alpine ground albedo operating directly on LINEAR HDR `.exr` textures:
 *  1. Gravel / damp earth curb transition + contact AO hugging the asphalt lip
 *  2. Sunlit alpine meadow grass blending HDR EXR texture + shared `grassTone`
 *  3. Dark earthy pine-needle forest duff (`forest_floor_diff.exr`) under spruce canopies
 *  4. Cool-slate / golden-lit Dolomite limestone cliff (`cliff_diff.exr`) on steep walls
 */
export function alpineGroundShade(
  worldPos: THREE.Node<'vec3'>,
  worldNormal: THREE.Node<'vec3'>,
  roadDist: THREE.Node<'float'>,
  biome: THREE.Node<'float'>,
  grassTex: THREE.Texture,
  forestTex: THREE.Texture,
  forestNorTex: THREE.Texture,
  cliffTex: THREE.Texture,
  cliffNorTex: THREE.Texture,
) {
  const xz = worldPos.xz;
  const gUV = xz.mul(0.16);
  const fUV = xz.mul(0.19);

  const grassSample = texture(grassTex, gUV).rgb;
  const tone = grassTone(xz);
  // Linear HDR grass texture already spans [0..1.24] — keep rich green visible even on far slopes
  const grassCol = grassSample.mul(tone.mul(4.8)).add(tone.mul(0.55));

  const forestSample = texture(forestTex, fUV).rgb;
  const forestN = texture(forestNorTex, fUV).rgb.mul(2.0).sub(1.0);
  const forestShaded = forestSample.mul(
    clamp(float(0.76).add(forestN.z.mul(0.34)), float(0.55), float(1.16)),
  );

  // Macro organic patch break-up under Alpine spruce trees
  const patchNoise = sin(xz.x.mul(0.13).sub(xz.y.mul(0.11))).mul(0.5).add(0.5);
  const underTrees = smoothstep(float(5.3), float(9.6), roadDist).mul(
    smoothstep(float(0.3), float(0.82), biome),
  );
  const duffMask = clamp(
    underTrees.mul(float(0.42).add(patchNoise.mul(0.46))),
    float(0.0),
    float(0.68),
  );
  const duffCol = forestShaded.mul(vec3(0.58, 0.50, 0.32));
  const afterDuff = mix(grassCol, duffCol, duffMask);

  // Gritty gravel/earth road lip + crisp contact AO right beside the asphalt edge
  const curbEdge = float(1.0).sub(smoothstep(float(4.25), float(5.85), roadDist));
  const curbDirt = forestShaded.mul(vec3(0.64, 0.54, 0.40));
  const afterCurb = mix(afterDuff, curbDirt, curbEdge.mul(0.52));
  const curbAO = mix(
    float(1.0),
    float(0.72),
    float(1.0).sub(smoothstep(float(4.25), float(5.15), roadDist)),
  );
  const groundCol = afterCurb.mul(curbAO);

  // Triplanar-style cliff rock blend on steep walls / high ledges
  const an = abs(worldNormal);
  const rockUV = mix(
    worldPos.xy,
    worldPos.zy,
    smoothstep(float(0.45), float(0.55), an.x.sub(an.z)),
  ).mul(0.055);
  const rockSample = texture(cliffTex, rockUV).rgb;
  const rockN = texture(cliffNorTex, rockUV).rgb.mul(2.0).sub(1.0);
  const rockCol = rockSample
    .mul(clamp(float(0.74).add(rockN.z.mul(0.32)).add(rockN.y.mul(0.14)), float(0.54), float(1.16)))
    .mul(vec3(0.96, 0.94, 0.92));

  const slopeMask = smoothstep(float(0.68), float(0.42), worldNormal.y);
  const heightMask = smoothstep(float(42.0), float(76.0), worldPos.y).mul(
    smoothstep(float(0.84), float(0.56), worldNormal.y),
  );
  const rockBlend = clamp(slopeMask.max(heightMask.mul(0.85)), float(0.0), float(1.0));

  return mix(groundCol, rockCol, rockBlend);
}
