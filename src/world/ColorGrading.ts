import * as THREE from 'three/webgpu';
import {
  cdl,
  clamp,
  dot,
  float,
  mix,
  screenUV,
  texture3D,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { lut3D } from 'three/addons/tsl/display/Lut3DNode.js';

export type GradePreset = 'Eifel Film' | 'Kodak 2383' | 'Raw AgX';

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function rgbToHsv(r: number, g: number, b: number): [number, number, number] {
  const maxC = Math.max(r, g, b);
  const minC = Math.min(r, g, b);
  const delta = maxC - minC;
  let h = 0;
  if (delta > 1e-6) {
    if (maxC === r) h = ((g - b) / delta + 6) % 6;
    else if (maxC === g) h = (b - r) / delta + 2;
    else h = (r - g) / delta + 4;
    h *= 60;
  }
  const s = maxC > 1e-6 ? delta / maxC : 0;
  return [h, s, maxC];
}

function hsvToRgb(h: number, s: number, v: number): [number, number, number] {
  const hh = ((h % 360) + 360) % 360;
  const c = v * s;
  const x = c * (1 - Math.abs(((hh / 60) % 2) - 1));
  const m = v - c;
  let r1 = 0;
  let g1 = 0;
  let b1 = 0;
  if (hh < 60) [r1, g1, b1] = [c, x, 0];
  else if (hh < 120) [r1, g1, b1] = [x, c, 0];
  else if (hh < 180) [r1, g1, b1] = [0, c, x];
  else if (hh < 240) [r1, g1, b1] = [0, x, c];
  else if (hh < 300) [r1, g1, b1] = [x, 0, c];
  else [r1, g1, b1] = [c, 0, x];
  return [r1 + m, g1 + m, b1 + m];
}

/**
 * Smooth Gaussian-like bell weight around a target hue (degrees, wrapped mod 360).
 */
function hueWeight(h: number, center: number, halfWidth: number): number {
  let d = Math.abs(h - center);
  if (d > 180) d = 360 - d;
  if (d >= halfWidth) return 0;
  const t = 1 - d / halfWidth;
  return t * t * (3 - 2 * t);
}

/**
 * Synthesizes an analytical 32x32x32 Kodak 2383 Golden Hour Alpine 3D LUT:
 *  1. Filmic S-curve contrast with softly lifted blacks (0.008) & smooth shoulder roll-off (>0.78)
 *  2. Rec.709-weighted Lift / Gamma / Gain split toning (cool teal-slate shadows vs warm amber highlights)
 *  3. Hue-vs-Hue & Hue-vs-Sat targeting forest greens, golden warmth, and sky cyan harmony
 *  4. Print film saturation density compression in midtones
 */
export function createKodak2383AlpineLUT(size = 32): THREE.Data3DTexture {
  const data = new Uint8Array(size * size * size * 4);
  const inv = 1 / (size - 1);

  for (let b = 0; b < size; b++) {
    const b0 = b * inv;
    for (let g = 0; g < size; g++) {
      const g0 = g * inv;
      for (let r = 0; r < size; r++) {
        const r0 = r * inv;

        // 1. Filmic S-curve contrast + soft black lift + shoulder compression
        const shapeChannel = (x: number): number => {
          const sCurve = x * x * (3 - 2 * x);
          let v = x * (1 - 0.38) + sCurve * 0.38;
          // Soft highlight shoulder roll-off above 0.78
          if (v > 0.78) {
            const t = (v - 0.78) / 0.22;
            v = 0.78 + 0.22 * (t / (0.85 + 0.15 * t) * 0.94);
          }
          // Soft lifted black floor (0.008)
          return clamp01(0.008 + v * 0.985);
        };

        let R = shapeChannel(r0);
        let G = shapeChannel(g0);
        let B = shapeChannel(b0);

        // 2. Lift / Gamma / Gain split toning anchored to Rec.709 luma
        const Y = clamp01(0.2126 * R + 0.7152 * G + 0.0722 * B);
        const wShadow = Math.pow(1 - Y, 2.3);
        const wMid = 4 * Y * (1 - Y);
        const wHigh = Math.pow(Y, 1.85);

        R += wShadow * -0.018 + wMid * 0.009 + wHigh * 0.044;
        G += wShadow * 0.005 + wMid * 0.002 + wHigh * 0.014;
        B += wShadow * 0.028 + wMid * -0.009 + wHigh * -0.038;

        R = clamp01(R);
        G = clamp01(G);
        B = clamp01(B);

        // 3. Kodak 2383 Hue-vs-Hue & Hue-vs-Sat + print density
        let [h, s, v] = rgbToHsv(R, G, B);

        // Forest greens (85-155°, peak near 115°): rotate slightly toward olive/warm pine, tame neon green
        const wGreen = hueWeight(h, 115, 38) * Math.min(1, s * 2.5);
        h += wGreen * -6.0;
        s *= 1 - wGreen * 0.05;

        // Golden hour warmth (18-58°, peak near 38°): tasteful amber/gold saturation boost
        const wGold = hueWeight(h, 38, 22) * Math.min(1, s * 2.2);
        s *= 1 + wGold * 0.14;

        // Cyan/blue sky edges (185-235°, peak near 210°): subtle cyan harmony & gentle desat
        const wSky = hueWeight(h, 210, 26) * Math.min(1, s * 2.2);
        h += wSky * -3.0;
        s *= 1 - wSky * 0.07;

        // Print film density: slightly deepen luminous saturated midtones
        s = clamp01(s);
        v *= 1 - 0.045 * s * wMid;

        [R, G, B] = hsvToRgb(h, s, clamp01(v));

        const idx = ((b * size + g) * size + r) * 4;
        data[idx] = Math.round(clamp01(R) * 255);
        data[idx + 1] = Math.round(clamp01(G) * 255);
        data[idx + 2] = Math.round(clamp01(B) * 255);
        data[idx + 3] = 255;
      }
    }
  }

  const tex = new THREE.Data3DTexture(data, size, size, size);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Synthesizes an analytical 32x32x32 moody early-autumn Eifel Nürburgring cinema LUT:
 *  - Crisp deep blacks (zero milky lift!) & rich filmic S-curve contrast with smooth highlight roll-off
 *  - Cool deep slate-teal shadow depth + clean neutral-silver highlights (zero muddy yellow wash)
 *  - Targeted HSV richness: +24% emerald/spruce greens, +30% autumn amber/copper, +22% kerb crimson
 */
export function createEifelOvercastCinemaLUT(size = 32): THREE.Data3DTexture {
  const data = new Uint8Array(size * size * size * 4);
  const inv = 1 / (size - 1);

  for (let b = 0; b < size; b++) {
    const b0 = b * inv;
    for (let g = 0; g < size; g++) {
      const g0 = g * inv;
      for (let r = 0; r < size; r++) {
        const r0 = r * inv;

        // 1. Deep punchy filmic S-curve (0.0 black floor -> crisp shadows, smooth shoulder > 0.80)
        const shapeChannel = (x: number): number => {
          const sCurve = x * x * (3 - 2 * x);
          let v = x * (1 - 0.56) + sCurve * 0.56;
          // Deepen lower-mid toe to eliminate washed-out gray veil
          v = Math.pow(clamp01(v), 1.09);
          if (v > 0.80) {
            const t = (v - 0.80) / 0.20;
            v = 0.80 + 0.20 * (t / (0.78 + 0.22 * t));
          }
          return clamp01(v);
        };

        let R = shapeChannel(r0);
        let G = shapeChannel(g0);
        let B = shapeChannel(b0);

        // 2. Cool slate-teal shadow depth / clean crisp silver overcast highlights
        const Y = clamp01(0.2126 * R + 0.7152 * G + 0.0722 * B);
        const wShadow = Math.pow(1 - Y, 2.2);
        const wMid = 4 * Y * (1 - Y);
        const wHigh = Math.pow(Y, 2.0);

        R += wShadow * -0.022 + wHigh * 0.004;
        G += wShadow * 0.002 + wHigh * 0.008;
        B += wShadow * 0.024 + wHigh * 0.014;

        R = clamp01(R);
        G = clamp01(G);
        B = clamp01(B);

        // 3. Targeted HSV vibrancy matching wet autumn Eifel Nürburgring photography
        let [h, s, v] = rgbToHsv(R, G, B);

        // Deep emerald grass & blue-emerald Norway spruce (85-168°)
        const wGreen = hueWeight(h, 126, 44) * Math.min(1, s * 2.8);
        h += wGreen * 4.0;
        s *= 1 + wGreen * 0.24;
        v *= 1 - wGreen * 0.08 * wMid;

        // Fiery autumn amber, ochre & russet-copper foliage (12-56°)
        const wAutumn = hueWeight(h, 32, 24) * Math.min(1, s * 2.6);
        s *= 1 + wAutumn * 0.30;

        // Crimson Nürburgring kerbs (345-15°)
        const wRed = hueWeight(h, 0, 18) * Math.min(1, s * 2.6);
        s *= 1 + wRed * 0.22;

        // Global subtle print saturation boost & rich midtone density
        s = clamp01(s * 1.12);
        v *= 1 - 0.055 * s * wMid;

        [R, G, B] = hsvToRgb(h, s, clamp01(v));

        const idx = ((b * size + g) * size + r) * 4;
        data[idx] = Math.round(clamp01(R) * 255);
        data[idx + 1] = Math.round(clamp01(G) * 255);
        data[idx + 2] = Math.round(clamp01(B) * 255);
        data[idx + 3] = 255;
      }
    }
  }

  const tex = new THREE.Data3DTexture(data, size, size, size);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Applies ASC CDL v1.2 primary balance -> active 3D LUT -> soft elliptical cinema vignette.
 * Scaling CDL by `lutIntensity` keeps 'Raw AgX' (`lutIntensity = 0`) cleanly ungraded.
 */
export function applyCinemaColorGrade(
  input: THREE.Node<'vec4'>,
  lutTex: THREE.Data3DTexture,
  lutIntensity: THREE.Node<'float'>,
): THREE.Node<'vec4'> {
  const c0 = clamp(input.rgb, vec3(0.0), vec3(1.0));
  const cdlGraded = cdl(
    vec4(c0, input.a),
    vec3(1.02, 1.02, 1.03),
    vec3(-0.012, -0.010, -0.006),
    vec3(1.08, 1.07, 1.06),
    float(1.16),
  );
  const cdlOut = vec4(mix(c0, clamp(cdlGraded.rgb, vec3(0.0), vec3(1.0)), lutIntensity), input.a);

  const lutOut = lut3D(cdlOut, texture3D(lutTex), 32, lutIntensity) as unknown as THREE.Node<'vec4'>;

  // Crisp subtle cinema vignette focusing eye down the gleaming wet track
  const centered = screenUV.sub(0.5).mul(vec2(1.0, 1.15));
  const vig = clamp(float(1.0).sub(dot(centered, centered).mul(0.32)), float(0.76), float(1.0));
  const finalVig = mix(float(1.0), vig, lutIntensity.clamp(0.0, 1.0).mul(0.88).add(0.12));

  return vec4(clamp(lutOut.rgb.mul(finalVig), vec3(0.0), vec3(1.0)), input.a);
}
