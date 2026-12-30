import * as THREE from 'three/webgpu';
import { seededRandom } from '../road/nordschleife';

function finishCanvasTexture(
  canvas: HTMLCanvasElement,
  colorSpace: THREE.ColorSpace,
  wrapS: THREE.Wrapping = THREE.RepeatWrapping,
  wrapT: THREE.Wrapping = THREE.RepeatWrapping,
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = colorSpace;
  tex.wrapS = wrapS;
  tex.wrapT = wrapT;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = 8;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Weathered Nürburgring fan asphalt graffiti decal (chalky white, blue, faded yellow
 * driver names, "GREEN HELL", "24h", "RING", arrows, tire-scuffed alpha mask).
 */
export function createTrackGraffitiTexture(): THREE.CanvasTexture {
  const size = 1024;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);

  const rand = seededRandom(2401);
  const phrases = [
    'GREEN HELL', 'NORDSCHLEIFE', '24H', 'RING', 'BREIDSCHEID', 'STEFAN',
    'SABINE ♥', 'FLAT OUT', 'MAX!', 'TOM + ANNA', 'GT3', 'NLS', 'EIFEL',
    'KARUSSELL', 'SEND IT', 'M POWER', '911', 'KEEP LEFT', 'GO!', '♥ RING',
    'BRÜNNCHEN', 'PFLANZGARTEN', 'ADENAU', 'HOHE ACHT', 'APEX ->', 'FAST',
  ];
  const palette = [
    'rgba(235, 232, 222, 0.72)',
    'rgba(215, 225, 238, 0.65)',
    'rgba(242, 214, 108, 0.60)',
    'rgba(225, 162, 160, 0.55)',
    'rgba(182, 218, 240, 0.58)',
  ];

  // Painted hand-lettered names & markings across the asphalt
  for (let i = 0; i < 42; i++) {
    ctx.save();
    const x = 60 + rand() * (size - 120);
    const y = 30 + rand() * (size - 60);
    const angle = (rand() - 0.5) * 0.65;
    const fontSize = 20 + Math.floor(rand() * 34);
    ctx.translate(x, y);
    ctx.rotate(angle);
    ctx.font = `700 ${fontSize}px "Arial Black", Impact, sans-serif`;
    ctx.fillStyle = palette[Math.floor(rand() * palette.length)];
    ctx.textAlign = 'center';
    ctx.fillText(phrases[Math.floor(rand() * phrases.length)], 0, 0);
    ctx.restore();
  }

  // Painted arrows, hearts, and chalk stripes
  for (let i = 0; i < 20; i++) {
    ctx.save();
    const x = rand() * size;
    const y = rand() * size;
    ctx.translate(x, y);
    ctx.rotate((rand() - 0.5) * Math.PI);
    ctx.strokeStyle = palette[Math.floor(rand() * palette.length)];
    ctx.lineWidth = 5 + rand() * 6;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(-36, 0);
    ctx.lineTo(36, 0);
    ctx.lineTo(18, -14);
    ctx.moveTo(36, 0);
    ctx.lineTo(18, 14);
    ctx.stroke();
    ctx.restore();
  }

  // Tire-track rubber scrubbing so graffiti looks authentically worn into tarmac
  ctx.globalCompositeOperation = 'destination-out';
  for (const laneX of [size * 0.27, size * 0.73]) {
    const grad = ctx.createLinearGradient(laneX - 110, 0, laneX + 110, 0);
    grad.addColorStop(0, 'rgba(0,0,0,0)');
    grad.addColorStop(0.5, 'rgba(0,0,0,0.58)');
    grad.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = grad;
    ctx.fillRect(laneX - 110, 0, 220, size);
  }

  return finishCanvasTexture(c, THREE.SRGBColorSpace, THREE.RepeatWrapping, THREE.RepeatWrapping);
}

/**
 * Galvanized corrugated Breidscheid acoustic barrier wall covered in colorful street-art
 * graffiti matching the real Wikimedia BreidscheidBridge.jpg photograph!
 */
export function createAcousticWallTexture(): THREE.CanvasTexture {
  const w = 1024;
  const h = 256;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;

  // Base galvanized weathered metal sheet panels
  ctx.fillStyle = '#9aa2a8';
  ctx.fillRect(0, 0, w, h);

  // Horizontal corrugation ribs
  for (let y = 0; y < h; y += 8) {
    ctx.fillStyle = y % 16 === 0 ? 'rgba(255,255,255,0.12)' : 'rgba(20,25,30,0.14)';
    ctx.fillRect(0, y, w, 4);
  }

  // Vertical panel seams
  for (let x = 0; x < w; x += 128) {
    ctx.fillStyle = 'rgba(40,46,52,0.45)';
    ctx.fillRect(x, 0, 4, h);
    ctx.fillStyle = 'rgba(220,228,234,0.22)';
    ctx.fillRect(x + 4, 0, 2, h);
  }

  // Colorful graffiti throw-ups inspired by BreidscheidBridge.jpg
  const drawPiece = (text: string, x: number, y: number, fill: string, outline: string, sz: number) => {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate((Math.sin(x * 0.03) * 0.06));
    ctx.font = `900 ${sz}px "Arial Black", Impact, sans-serif`;
    ctx.lineJoin = 'round';
    ctx.lineWidth = 10;
    ctx.strokeStyle = outline;
    ctx.strokeText(text, 0, 0);
    ctx.fillStyle = fill;
    ctx.fillText(text, 0, 0);
    ctx.restore();
  };

  drawPiece('RING', 56, 178, '#e6b830', '#16181b', 74);
  drawPiece('24H', 292, 165, '#3da8d8', '#151922', 66);
  drawPiece('ADENAU', 462, 182, '#e25c42', '#1c1816', 54);
  drawPiece('GT3', 735, 162, '#62c478', '#141c16', 64);
  drawPiece('NÜR', 875, 188, '#f0d85c', '#181a1e', 56);

  // Fine marker signatures / tags along upper strip
  const rand = seededRandom(8842);
  ctx.font = '700 18px sans-serif';
  const tags = ['JOEY', 'FREDDY', 'MAX', 'RING!', 'EIFEL', 'LUKAS', '2025', 'NLS', 'M3'];
  for (let i = 0; i < 36; i++) {
    ctx.fillStyle = i % 3 === 0 ? '#1e242b' : i % 3 === 1 ? '#295a88' : '#7b2a2a';
    ctx.fillText(tags[i % tags.length], 16 + rand() * (w - 80), 42 + rand() * 48);
  }

  // Bottom grime gradient
  const grime = ctx.createLinearGradient(0, h - 60, 0, h);
  grime.addColorStop(0, 'rgba(30,28,24,0)');
  grime.addColorStop(1, 'rgba(30,28,24,0.42)');
  ctx.fillStyle = grime;
  ctx.fillRect(0, h - 60, w, 60);

  return finishCanvasTexture(c, THREE.SRGBColorSpace, THREE.RepeatWrapping, THREE.ClampToEdgeWrapping);
}

/**
 * Generates an official German Nordschleife white kilometer marker sign (matching KlostertalKmSign.jpg).
 */
export function createKmSignTexture(km: number): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 320;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#f2f1eb';
  ctx.fillRect(0, 0, 256, 320);
  ctx.strokeStyle = '#181a1d';
  ctx.lineWidth = 14;
  ctx.strokeRect(10, 10, 236, 300);

  // Number
  ctx.fillStyle = '#14161a';
  ctx.font = '900 132px "Arial Narrow", Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(String(km), 128, 128);

  // "km"
  ctx.font = '700 54px Arial, sans-serif';
  ctx.fillText('km', 128, 224);

  // Small blue/yellow sponsor bar at bottom (like BILSTEIN badge in real photo)
  ctx.fillStyle = '#1d4d8f';
  ctx.fillRect(28, 260, 118, 30);
  ctx.fillStyle = '#f2c12e';
  ctx.fillRect(146, 260, 82, 30);
  ctx.fillStyle = '#ffffff';
  ctx.font = '700 17px Arial, sans-serif';
  ctx.fillText('RING', 87, 276);
  ctx.fillStyle = '#111';
  ctx.fillText('20.8', 187, 276);

  return finishCanvasTexture(c, THREE.SRGBColorSpace, THREE.ClampToEdgeWrapping, THREE.ClampToEdgeWrapping);
}

/**
 * Generates an overhead Nürburgring bridge banner texture (e.g. BILSTEIN, BMW M, NÜRBURGRING, ADAC).
 */
export function createBridgeBannerTexture(
  title: string,
  subtitle: string,
  bgHex: string,
  fgHex: string,
  accentHex: string,
): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 1024;
  c.height = 192;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = bgHex;
  ctx.fillRect(0, 0, c.width, c.height);

  // Accent racing stripes
  ctx.fillStyle = accentHex;
  ctx.fillRect(0, 0, c.width, 16);
  ctx.fillRect(0, c.height - 16, c.width, 16);

  ctx.fillStyle = fgHex;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = '900 76px "Arial Black", Arial, sans-serif';
  ctx.fillText(title, c.width / 2, subtitle ? 86 : 98);

  if (subtitle) {
    ctx.font = '700 28px Arial, sans-serif';
    ctx.fillStyle = accentHex;
    ctx.fillText(subtitle, c.width / 2, 146);
  }

  return finishCanvasTexture(c, THREE.SRGBColorSpace, THREE.ClampToEdgeWrapping, THREE.ClampToEdgeWrapping);
}

/**
 * Crisp alpha-tested diamond galvanized wire-mesh texture for FIA catch fences.
 */
export function createCatchFenceTexture(): THREE.CanvasTexture {
  const size = 256;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, size, size);

  ctx.strokeStyle = 'rgba(176, 182, 188, 0.92)';
  ctx.lineWidth = 3.2;

  const step = 32;
  for (let i = -size; i <= size * 2; i += step) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + size, size);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(i + size, 0);
    ctx.lineTo(i, size);
    ctx.stroke();
  }

  // Heavy horizontal steel tension cables every 64px
  ctx.fillStyle = 'rgba(120, 126, 134, 0.98)';
  for (const y of [0, 64, 128, 192, 248]) {
    ctx.fillRect(0, y, size, 8);
  }

  return finishCanvasTexture(c, THREE.SRGBColorSpace, THREE.RepeatWrapping, THREE.RepeatWrapping);
}

/**
 * Generates a crisp trackside section name board texture (e.g. "Karussell", "Brünnchen").
 */
export function createSectionBoardTexture(name: string, km: number): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 160;
  const ctx = c.getContext('2d')!;

  ctx.fillStyle = '#1b3d2b';
  ctx.fillRect(0, 0, 512, 160);
  ctx.strokeStyle = '#eceae2';
  ctx.lineWidth = 10;
  ctx.strokeRect(8, 8, 496, 144);

  ctx.fillStyle = '#f2efe6';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = '800 50px "Arial Black", Arial, sans-serif';
  ctx.fillText(name.slice(0, 20), 256, 66);

  ctx.fillStyle = '#d4b45c';
  ctx.font = '700 28px Arial, sans-serif';
  ctx.fillText(`NORDSCHLEIFE  ·  ${km.toFixed(1)} KM`, 256, 120);

  return finishCanvasTexture(c, THREE.SRGBColorSpace, THREE.ClampToEdgeWrapping, THREE.ClampToEdgeWrapping);
}

/**
 * Generates corrugated galvanized Armco W-beam texture (horizontal ridges + subtle weathering).
 */
export function createArmcoTexture(): THREE.CanvasTexture {
  const w = 256;
  const h = 256;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d')!;

  // Base galvanized zinc
  ctx.fillStyle = '#b4bcc2';
  ctx.fillRect(0, 0, w, h);

  // Triple-stack W-beam shadow & highlight bands
  const bands = [0, 85, 170];
  for (const by of bands) {
    const g = ctx.createLinearGradient(0, by, 0, by + 84);
    g.addColorStop(0.0, '#727a82');
    g.addColorStop(0.20, '#cfd6dc');
    g.addColorStop(0.45, '#687078');
    g.addColorStop(0.70, '#c6ced4');
    g.addColorStop(1.0, '#5a626a');
    ctx.fillStyle = g;
    ctx.fillRect(0, by, w, 84);
  }

  // Bolt & splice seam
  ctx.fillStyle = 'rgba(35, 38, 42, 0.55)';
  ctx.fillRect(126, 0, 4, h);
  for (const by of [24, 60, 108, 146, 194, 232]) {
    ctx.fillStyle = '#40454a';
    ctx.beginPath();
    ctx.arc(116, by, 4, 0, Math.PI * 2);
    ctx.arc(140, by, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  return finishCanvasTexture(c, THREE.SRGBColorSpace, THREE.RepeatWrapping, THREE.ClampToEdgeWrapping);
}
