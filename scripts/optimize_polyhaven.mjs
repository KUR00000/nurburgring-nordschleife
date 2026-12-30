/**
 * Optimize downloaded Poly Haven CC0 photogrammetry GLTFs into lightweight browser GLBs
 * with normalized bounds (minY = 0, height = 1.0) and WebP PBR textures (max 512 px):
 *   - boulder_01       -> public/assets/models/rock_boulder.glb
 *   - rock_moss_set_02 -> public/assets/models/rock_moss.glb
 *   - fern_02          -> public/assets/models/fern_roadside.glb (preserves authored fronds & alpha MASK)
 *   - shrub_03         -> public/assets/models/shrub_roadside.glb (preserves alpha MASK)
 *
 * Usage: node scripts/optimize_polyhaven.mjs
 */

import fs from 'node:fs';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { simplify, textureCompress, dedup, prune, weld } from '@gltf-transform/functions';
import { MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';

const ROOT = '/home/kuro/higt';
const CACHE = path.join(ROOT, '.cache/polyhaven');
const OUT_DIR = path.join(ROOT, 'public/assets/models');
fs.mkdirSync(OUT_DIR, { recursive: true });

await MeshoptSimplifier.ready;

const JOBS = [
  {
    id: 'boulder_01',
    dst: 'rock_boulder.glb',
    targetTris: 2800,
    error: 0.35,
    lockBorder: false,
    maxTex: 512,
    isFoliage: false,
  },
  {
    id: 'rock_moss_set_02',
    dst: 'rock_moss.glb',
    targetTris: 2800,
    error: 0.06,
    lockBorder: false,
    maxTex: 512,
    isFoliage: false,
  },
  {
    id: 'fern_02',
    dst: 'fern_roadside.glb',
    targetTris: 3600,
    error: 0.04,
    lockBorder: true,
    maxTex: 512,
    isFoliage: true,
  },
  {
    id: 'shrub_03',
    dst: 'shrub_roadside.glb',
    targetTris: 4800,
    error: 0.05,
    lockBorder: true,
    maxTex: 512,
    isFoliage: true,
  },
  {
    id: 'dry_branches_medium_01',
    dst: 'dry_branch.glb',
    targetTris: 1600,
    error: 0.06,
    lockBorder: false,
    maxTex: 512,
    isFoliage: false,
    pickSingleMesh: true,
  },
  {
    id: 'bark_debris_01',
    dst: 'bark_debris.glb',
    targetTris: 1200,
    error: 0.06,
    lockBorder: false,
    maxTex: 512,
    isFoliage: false,
    pickSingleMesh: true,
  },
  {
    id: 'tree_stump_01',
    dst: 'tree_stump.glb',
    targetTris: 2200,
    error: 0.06,
    lockBorder: false,
    maxTex: 512,
    isFoliage: false,
    pickSingleMesh: false,
  },
];

const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);

function countTris(doc) {
  let tris = 0;
  for (const mesh of doc.getRoot().listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const idx = prim.getIndices();
      if (idx) tris += idx.getCount() / 3;
      else {
        const pos = prim.getAttribute('POSITION');
        if (pos) tris += pos.getCount() / 3;
      }
    }
  }
  return Math.round(tris);
}

function normalizeAllNodes(doc, pickSingleMesh = false) {
  // For multi-rock sets like rock_moss_set_02, keep only the largest rock so instancing
  // never stamps a wide row of 5 rocks hanging off a hillside!
  if (pickSingleMesh) {
    const meshes = doc.getRoot().listMeshes();
    if (meshes.length > 1) {
      let best = meshes[0];
      let bestTris = 0;
      for (const m of meshes) {
        let t = 0;
        for (const p of m.listPrimitives()) {
          t += (p.getIndices()?.getCount() || p.getAttribute('POSITION')?.getCount() || 0) / 3;
        }
        if (t > bestTris) {
          bestTris = t;
          best = m;
        }
      }
      for (const node of doc.getRoot().listNodes()) {
        if (node.getMesh() && node.getMesh() !== best) {
          node.dispose();
        }
      }
      for (const m of meshes) {
        if (m !== best) m.dispose();
      }
    }
  }

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (const node of doc.getRoot().listNodes()) {
    const mesh = node.getMesh();
    if (!mesh) continue;
    const mat = node.getWorldMatrix();
    for (const prim of mesh.listPrimitives()) {
      const pos = prim.getAttribute('POSITION');
      if (!pos) continue;
      for (let i = 0; i < pos.getCount(); i++) {
        const [x, y, z] = pos.getElement(i, [0, 0, 0]);
        const wx = mat[0] * x + mat[4] * y + mat[8] * z + mat[12];
        const wy = mat[1] * x + mat[5] * y + mat[9] * z + mat[13];
        const wz = mat[2] * x + mat[6] * y + mat[10] * z + mat[14];
        if (wx < minX) minX = wx;
        if (wy < minY) minY = wy;
        if (wz < minZ) minZ = wz;
        if (wx > maxX) maxX = wx;
        if (wy > maxY) maxY = wy;
        if (wz > maxZ) maxZ = wz;
      }
    }
  }

  const cx = 0.5 * (minX + maxX);
  const cz = 0.5 * (minZ + maxZ);
  const height = Math.max(1e-5, maxY - minY);
  const invH = 1.0 / height;

  for (const node of doc.getRoot().listNodes()) {
    const mesh = node.getMesh();
    if (!mesh) continue;
    const mat = node.getWorldMatrix();
    for (const prim of mesh.listPrimitives()) {
      const pos = prim.getAttribute('POSITION');
      if (!pos) continue;
      for (let i = 0; i < pos.getCount(); i++) {
        const [x, y, z] = pos.getElement(i, [0, 0, 0]);
        const wx = mat[0] * x + mat[4] * y + mat[8] * z + mat[12];
        const wy = mat[1] * x + mat[5] * y + mat[9] * z + mat[13];
        const wz = mat[2] * x + mat[6] * y + mat[10] * z + mat[14];
        pos.setElement(i, [(wx - cx) * invH, (wy - minY) * invH, (wz - cz) * invH]);
      }
    }
    node.setTranslation([0, 0, 0]);
    node.setRotation([0, 0, 0, 1]);
    node.setScale([1, 1, 1]);
  }
}

for (const job of JOBS) {
  const srcPath = path.join(CACHE, job.id, `${job.id}_1k.gltf`);
  const dstPath = path.join(OUT_DIR, job.dst);
  const t0 = Date.now();

  console.log(`\n=== ${job.id} -> ${job.dst} ===`);
  const doc = await io.read(srcPath);
  const rawTris = countTris(doc);
  console.log(`  raw tris: ${rawTris.toLocaleString()}`);

  normalizeAllNodes(doc, job.pickSingleMesh ?? job.id === 'rock_moss_set_02');
  const postPickTris = countTris(doc);

  if (postPickTris > job.targetTris) {
    if (!job.isFoliage) {
      await doc.transform(weld({ tolerance: 0.001 }));
    }
    const ratio = Math.max(0.01, Math.min(1, job.targetTris / postPickTris));
    await doc.transform(
      simplify({
        simplifier: MeshoptSimplifier,
        ratio,
        error: job.error,
        lockBorder: job.lockBorder,
      }),
    );
  }

  await doc.transform(prune(), dedup());

  for (const mat of doc.getRoot().listMaterials()) {
    if (job.isFoliage) {
      mat.setAlphaMode('MASK');
      mat.setAlphaCutoff(0.36);
      mat.setDoubleSided(true);
    } else {
      mat.setAlphaMode('OPAQUE');
      mat.setDoubleSided(false);
    }
  }

  // Compress textures to WebP while preserving alpha channel for foliage
  await doc.transform(
    textureCompress({
      encoder: sharp,
      targetFormat: 'webp',
      resize: [job.maxTex, job.maxTex],
      quality: 82,
    }),
  );

  await io.write(dstPath, doc);
  const finalTris = countTris(doc);
  const kb = fs.statSync(dstPath).size / 1024;
  console.log(
    `  done in ${((Date.now() - t0) / 1000).toFixed(1)}s: ${postPickTris.toLocaleString()} -> ${finalTris.toLocaleString()} tris, ${kb.toFixed(1)} KB`,
  );
}
