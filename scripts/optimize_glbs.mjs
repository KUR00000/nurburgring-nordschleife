/**
 * Optimize Meshopt-compressed Tripo GLBs (KHR_mesh_quantization + EXT_meshopt_compression)
 * into tiny, browser-ready standard GLBs with:
 *   - Decimated triangle counts (via MeshoptSimplifier)
 *   - Base pivot normalized to Y = 0 and total height normalized to 1.0 m
 *   - Resized WebP PBR textures (max 512 px, 256 px for fence post)
 *
 * Usage: node scripts/optimize_glbs.mjs
 */

import fs from 'node:fs';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { dequantize, simplify, textureCompress, dedup, prune } from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';

const ROOT = '/home/kuro/higt';
const OUT_DIR = path.join(ROOT, 'public/assets/models');
fs.mkdirSync(OUT_DIR, { recursive: true });

await MeshoptDecoder.ready;
await MeshoptSimplifier.ready;

const JOBS = [
  { src: 'conifuroustree.glb', dst: 'tree_pine.glb', targetTris: 4500, maxTex: 512, error: 0.45 },
  { src: 'oak.glb', dst: 'tree_oak.glb', targetTris: 4500, maxTex: 512, error: 0.45 },
  { src: 'rock.glb', dst: 'rock_boulder.glb', targetTris: 1500, maxTex: 512, error: 0.45 },
  { src: 'bush.glb', dst: 'bush_roadside.glb', targetTris: 2200, maxTex: 512, error: 0.55 },
  { src: 'fence.glb', dst: 'fence_post.glb', targetTris: 500, maxTex: 256, error: 0.45 },
];

const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    'meshopt.decoder': MeshoptDecoder,
  });

function countTris(doc) {
  let tris = 0;
  for (const mesh of doc.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const idx = prim.getIndices();
      if (idx) tris += idx.getCount() / 3;
    }
  }
  return Math.round(tris);
}

function normalizeGeometry(doc) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const mesh of doc.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const pos = prim.getAttribute('POSITION');
      if (!pos) continue;
      for (let i = 0; i < pos.getCount(); i++) {
        const v = pos.getElement(i, [0, 0, 0]);
        if (v[0] < minX) minX = v[0];
        if (v[1] < minY) minY = v[1];
        if (v[2] < minZ) minZ = v[2];
        if (v[0] > maxX) maxX = v[0];
        if (v[1] > maxY) maxY = v[1];
        if (v[2] > maxZ) maxZ = v[2];
      }
    }
  }

  const cx = 0.5 * (minX + maxX);
  const cz = 0.5 * (minZ + maxZ);
  const height = Math.max(1e-6, maxY - minY);
  const invH = 1.0 / height;

  for (const mesh of doc.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const pos = prim.getAttribute('POSITION');
      if (!pos) continue;
      for (let i = 0; i < pos.getCount(); i++) {
        const v = pos.getElement(i, [0, 0, 0]);
        pos.setElement(i, [(v[0] - cx) * invH, (v[1] - minY) * invH, (v[2] - cz) * invH]);
      }
    }
  }

  // Clear node transforms so raw normalized positions match world positions
  for (const node of doc.getRoot().listNodes()) {
    node.setTranslation([0, 0, 0]);
    node.setRotation([0, 0, 0, 1]);
    node.setScale([1, 1, 1]);
  }
}

for (const job of JOBS) {
  const srcPath = path.join(ROOT, job.src);
  const dstPath = path.join(OUT_DIR, job.dst);
  const t0 = Date.now();

  console.log(`\n=== ${job.src} -> ${job.dst} ===`);
  const doc = await io.read(srcPath);
  const rawTris = countTris(doc);
  console.log(`  raw tris: ${rawTris.toLocaleString()}`);

  // Remove Meshopt & quantization extensions so output is standard GLB loadable everywhere
  for (const ext of doc.getRoot().listExtensionsUsed()) {
    const name = ext.extensionName;
    if (name === 'EXT_meshopt_compression' || name === 'KHR_mesh_quantization') {
      ext.dispose();
    }
  }

  // Dequantize attributes into standard float32 so simplify & bounding box math are exact
  await doc.transform(dequantize());

  // Simplify mesh toward targetTris while keeping silhouette & UVs intact
  const ratio = Math.max(0.0001, Math.min(1, job.targetTris / Math.max(1, rawTris)));
  await doc.transform(
    simplify({
      simplifier: MeshoptSimplifier,
      ratio,
      error: job.error,
      lockBorder: false,
    }),
  );

  // Clean duplicate vertices/unused attributes and normalize base pivot to Y=0, height=1.0
  await doc.transform(prune(), dedup());
  normalizeGeometry(doc);

  // Enforce OPAQUE materials so Tripo foliage/wood never depth-sorts weirdly
  for (const mat of doc.getRoot().listMaterials()) {
    mat.setAlphaMode('OPAQUE');
    mat.setDoubleSided(false);
  }

  // Resize & compress embedded PBR textures to WebP
  await doc.transform(
    textureCompress({
      encoder: sharp,
      targetFormat: 'webp',
      resize: [job.maxTex, job.maxTex],
      quality: 78,
    }),
  );

  await io.write(dstPath, doc);

  const finalTris = countTris(doc);
  const sizeKB = fs.statSync(dstPath).size / 1024;
  console.log(
    `  done in ${((Date.now() - t0) / 1000).toFixed(1)}s: tris=${finalTris.toLocaleString()}, size=${sizeKB.toFixed(1)} KB`,
  );
}
