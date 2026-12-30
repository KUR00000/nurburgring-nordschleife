/**
 * Extract 2 real 3D bent-blade grass clumps from Poly Haven CC0 `grass_medium_01`
 * into public/assets/models/grass_clump_a.glb and grass_clump_b.glb.
 * Normalized to base pivot minY = 0 and total height = 1.0 m, WebP 512px textures.
 */

import fs from 'node:fs';
import path from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { textureCompress, dedup, prune } from '@gltf-transform/functions';
import sharp from 'sharp';

const SRC = '/home/kuro/higt/.cache/polyhaven/grass_medium_01/grass_medium_01_1k.gltf';
const OUT_DIR = '/home/kuro/higt/public/assets/models';
fs.mkdirSync(OUT_DIR, { recursive: true });

const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);

const TARGETS = [
  { name: 'grass_medium_01_small_a_LOD0', dst: 'grass_clump_a.glb' },
  { name: 'grass_medium_01_tall_a_LOD0', dst: 'grass_clump_b.glb' },
];

for (const target of TARGETS) {
  const doc = await io.read(SRC);
  const nodes = doc.getRoot().listNodes();
  const keepNode = nodes.find((n) => n.getName() === target.name);
  if (!keepNode) {
    console.log('Available nodes:', nodes.map((n) => n.getName()));
    throw new Error(`Node ${target.name} not found`);
  }
  const keepMesh = keepNode.getMesh();

  for (const n of nodes) {
    if (n !== keepNode) n.dispose();
  }
  for (const m of doc.getRoot().listMeshes()) {
    if (m !== keepMesh) m.dispose();
  }

  await doc.transform(prune(), dedup());

  // Normalize minY=0, height=1.0, XZ centered
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let tris = 0;
  for (const p of keepMesh.listPrimitives()) {
    const pos = p.getAttribute('POSITION');
    tris += (p.getIndices()?.getCount() || pos.getCount()) / 3;
    for (let i = 0; i < pos.getCount(); i++) {
      const [x, y, z] = pos.getElement(i, [0, 0, 0]);
      if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
      if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
    }
  }
  const cx = 0.5 * (minX + maxX);
  const cz = 0.5 * (minZ + maxZ);
  const invH = 1.0 / Math.max(1e-5, maxY - minY);
  for (const p of keepMesh.listPrimitives()) {
    const pos = p.getAttribute('POSITION');
    for (let i = 0; i < pos.getCount(); i++) {
      const [x, y, z] = pos.getElement(i, [0, 0, 0]);
      pos.setElement(i, [(x - cx) * invH, (y - minY) * invH, (z - cz) * invH]);
    }
  }
  keepNode.setTranslation([0, 0, 0]);
  keepNode.setRotation([0, 0, 0, 1]);
  keepNode.setScale([1, 1, 1]);

  for (const mat of doc.getRoot().listMaterials()) {
    mat.setAlphaMode('MASK');
    mat.setAlphaCutoff(0.38);
    mat.setDoubleSided(true);
  }

  await doc.transform(
    textureCompress({
      encoder: sharp,
      targetFormat: 'webp',
      resize: [512, 512],
      quality: 82,
    }),
  );

  const dstPath = path.join(OUT_DIR, target.dst);
  await io.write(dstPath, doc);
  console.log(`[ok] ${target.dst}: ${target.name} -> ${Math.round(tris)} tris, ${(fs.statSync(dstPath).size / 1024).toFixed(1)} KB`);
}
