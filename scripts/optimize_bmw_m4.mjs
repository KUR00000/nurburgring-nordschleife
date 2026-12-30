import fs from 'node:fs';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { prune, simplifyPrimitive, textureCompress, weld } from '@gltf-transform/functions';
import { MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';

const SRC = '/home/kuro/higt/bmw_m4_redeyes_v3.glb';
const DST = '/home/kuro/higt/public/assets/models/bmw_m4_redeyes_opt.glb';

await MeshoptSimplifier.ready;

const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
const doc = await io.read(SRC);
const root = doc.getRoot();

const countTris = () => {
  let total = 0;
  for (const m of root.listMeshes()) {
    for (const p of m.listPrimitives()) {
      const idx = p.getIndices();
      const pos = p.getAttribute('POSITION');
      total += idx ? idx.getCount() / 3 : pos ? pos.getCount() / 3 : 0;
    }
  }
  return Math.round(total);
};

const beforeTris = countTris();
const beforeBytes = fs.statSync(SRC).size;

// Weld shared vertices first (preserves attributes/UVs/normals safely)
await doc.transform(weld());

// Targeted per-mesh simplification: aggressively slim 61k-tri forged rims & dense inner engine/interior,
// preserve sharp silhouettes on exterior body panels, carbon wing, lights, and badges!
for (const mesh of root.listMeshes()) {
  for (const prim of mesh.listPrimitives()) {
    const idx = prim.getIndices();
    const pos = prim.getAttribute('POSITION');
    const tris = idx ? idx.getCount() / 3 : pos ? pos.getCount() / 3 : 0;
    if (tris < 400) continue;

    const matName = (prim.getMaterial()?.getName() || '').toLowerCase();
    let ratio = 0.24;
    let error = 0.004;
    if (matName === 'rims') {
      ratio = 0.065; // 61.4k -> ~4.0k tris per wheel!
      error = 0.012;
    } else if (matName.includes('engine') || matName.includes('interior')) {
      ratio = 0.14;
      error = 0.008;
    } else if (matName.includes('hl_plastic') || matName.includes('lightfr') || matName.includes('drl') || matName.includes('grille')) {
      ratio = 0.18;
      error = 0.006;
    } else if (matName.includes('paint') || matName.includes('carbon') || matName.includes('glass') || matName.includes('window') || matName === 'tyre') {
      ratio = 0.30;
      error = 0.0025;
    } else if (tris > 12000) {
      ratio = 0.16;
      error = 0.005;
    } else {
      ratio = 0.35;
      error = 0.002;
    }

    try {
      simplifyPrimitive(prim, {
        simplifier: MeshoptSimplifier,
        ratio,
        error,
        lockBorder: false,
      });
    } catch (err) {
      console.warn('skip prim', matName, err?.message);
    }
  }
}

await doc.transform(
  prune(),
  textureCompress({
    encoder: sharp,
    resize: [1024, 1024],
    quality: 82,
    targetFormat: 'webp',
  }),
);

fs.mkdirSync(path.dirname(DST), { recursive: true });
await io.write(DST, doc);

const afterTris = countTris();
const afterBytes = fs.statSync(DST).size;

// Verify articulated nodes remain intact
const required = ['BODY_0', 'WHEEL_LF_5', 'WHEEL_LR_6', 'WHEEL_RF_7', 'WHEEL_RR_8', 'SUSP_LF_1', 'SUSP_RF_3'];
const present = new Set(root.listNodes().map((n) => n.getName()));
const missing = required.filter((r) => !present.has(r));

console.log(`[BMW Optimize] Tris: ${beforeTris.toLocaleString()} -> ${afterTris.toLocaleString()} (${((afterTris / beforeTris) * 100).toFixed(1)}%)`);
console.log(`[BMW Optimize] Size: ${(beforeBytes / 1048576).toFixed(1)} MB -> ${(afterBytes / 1048576).toFixed(1)} MB`);
console.log(`[BMW Optimize] Required nodes missing: ${missing.length === 0 ? 'NONE (all 7 intact!)' : missing.join(', ')}`);
