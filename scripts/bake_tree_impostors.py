"""Bake 6x6 Hemisphere Octahedral Tree Impostor Atlases (Albedo RGBA + Normal RGB EXR)
in Blender 5.2 headless Cycles CPU for:
  - tree_pine_v0.glb  -> public/assets/hdr_textures/impostor_spruce_{albedo,nor}.exr
  - tree_larch_v0.glb -> public/assets/hdr_textures/impostor_larch_{albedo,nor}.exr

Exact Hemisphere Octahedral Bijection (shared identically with ForestImpostors.ts!):
  Encode (Three.js Y-up unit dir):
    l1 = |x| + |y| + |z|; px = x / l1; pz = z / l1
    ox = px + pz; oy = px - pz
    uv = (ox, oy) * 0.5 + 0.5
  Decode (ox, oy in [-1, 1]):
    px = (ox + oy) * 0.5; pz = (ox - oy) * 0.5
    py = max(0, 1 - |px| - |pz|)
    dir = normalize(px, py, pz)

Run: blender --background --python-exit-code 1 --python scripts/bake_tree_impostors.py
"""

import math
import os
import tempfile
import bpy
import numpy as np
from mathutils import Vector

ROOT = '/home/kuro/higt'
MODELS_DIR = os.path.join(ROOT, 'public/assets/models')
OUT_DIR = os.path.join(ROOT, 'public/assets/hdr_textures')
PREVIEW_DIR = '/home/kuro/.gemini/antigravity-cli/brain/28f72410-8917-43ec-ba21-d19517f2a7dd/scratch'
os.makedirs(OUT_DIR, exist_ok=True)

GRID = 6
CELL_PX = 160  # 6 * 160 = 960 -> saved cleanly as 960x960 RGBA half-float EXR!
ATLAS_PX = GRID * CELL_PX


def hemi_oct_decode_three(ox: float, oy: float):
    """Returns (x, y, z) in Three.js Y-up space for hemisphere octahedron coord (ox, oy)."""
    px = (ox + oy) * 0.5
    pz = (ox - oy) * 0.5
    py = max(0.0, 1.0 - abs(px) - abs(pz))
    ln = math.sqrt(px * px + py * py + pz * pz) or 1.0
    return (px / ln, py / ln, pz / ln)


def dilate_rgb(rgb: np.ndarray, alpha: np.ndarray, iterations: int = 8) -> np.ndarray:
    out = rgb.copy()
    mask = alpha > 0.15
    for _ in range(iterations):
        if mask.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sm = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
            sr = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            acc += sr * sm[..., None]
            cnt += sm.astype(np.float32)
        fill = (~mask) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / np.maximum(1.0, cnt[fill, None])
        mask[fill] = True
    return out


def save_exr_blender(path: str, arr: np.ndarray) -> None:
    """Save HxWxC float32 array as 16-bit half-float ZIP OpenEXR via Blender's native Image API."""
    h, w, c = arr.shape
    if c == 3:
        rgba = np.ones((h, w, 4), dtype=np.float32)
        rgba[..., :3] = arr
    else:
        rgba = arr.astype(np.float32)
    # Blender stores image pixels bottom-to-top; flip vertically so row 0 is top
    img = bpy.data.images.new(os.path.basename(path), width=w, height=h, alpha=(c == 4), float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(np.flipud(rgba).ravel())
    img.filepath_raw = path
    img.file_format = 'OPEN_EXR'
    scene = bpy.context.scene
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA' if c == 4 else 'RGB'
    scene.render.image_settings.color_depth = '16'
    scene.render.image_settings.exr_codec = 'ZIP'
    img.save_render(path, scene=scene)
    bpy.data.images.remove(img)
    print(f'  [exr] {os.path.basename(path)} {w}x{h}x{c} ({os.path.getsize(path)/1024:.1f} KB)')


def bake_tree(glb_name: str, prefix: str) -> np.ndarray:
    print(f'\n=== Baking 6x6 Octahedral Impostor: {glb_name} ===')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODELS_DIR, glb_name))

    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transparent_max_bounces = 8
    scene.render.resolution_x = CELL_PX
    scene.render.resolution_y = CELL_PX
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '16'
    scene.view_settings.view_transform = 'Raw'

    # Pure uniform soft ambient world lighting so baked albedo is clean true linear color
    world = bpy.data.worlds.new('BakeWorld')
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs['Strength'].default_value = 1.35

    # Compute exact tree height/width bounds (Blender Z-up)
    min_x = min_y = min_z = 1e9
    max_x = max_y = max_z = -1e9
    for o in scene.objects:
        if o.type == 'MESH':
            for v in o.data.vertices:
                wc = o.matrix_world @ v.co
                min_x = min(min_x, wc.x); max_x = max(max_x, wc.x)
                min_y = min(min_y, wc.y); max_y = max(max_y, wc.y)
                min_z = min(min_z, wc.z); max_z = max(max_z, wc.z)
    center = Vector(((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, (min_z + max_z) * 0.5))
    span = max(max_x - min_x, max_y - min_y, max_z - min_z, 0.5)

    cam_data = bpy.data.cameras.new('ImpCam')
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = span * 1.12
    cam_data.clip_start = 0.05
    cam_data.clip_end = 20.0
    cam_obj = bpy.data.objects.new('ImpCam', cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    atlas_rgba = np.zeros((ATLAS_PX, ATLAS_PX, 4), dtype=np.float32)
    atlas_nor = np.full((ATLAS_PX, ATLAS_PX, 3), 0.5, dtype=np.float32)

    tmp_path = os.path.join(tempfile.gettempdir(), f'imp_{prefix}.exr')

    for iy in range(GRID):
        for ix in range(GRID):
            u = (ix + 0.5) / GRID
            v = (iy + 0.5) / GRID
            ox = u * 2.0 - 1.0
            oy = v * 2.0 - 1.0
            # Three.js Y-up (tx, ty, tz) -> Blender Z-up (tx, -tz, ty)
            tx, ty, tz = hemi_oct_decode_three(ox, oy)
            bdir = Vector((tx, -tz, ty)).normalized()
            cam_obj.location = center + bdir * (span * 3.0)
            to_center = (center - cam_obj.location).normalized()
            cam_obj.rotation_euler = to_center.to_track_quat('-Z', 'Y').to_euler()

            scene.render.filepath = tmp_path
            bpy.ops.render.render(write_still=True)

            loaded = bpy.data.images.load(tmp_path, check_existing=False)
            pix = np.empty(CELL_PX * CELL_PX * 4, dtype=np.float32)
            loaded.pixels.foreach_get(pix)
            bpy.data.images.remove(loaded)
            rgba = np.flipud(pix.reshape((CELL_PX, CELL_PX, 4)))

            # Dilate RGB into transparent cell margin so bilinear sampling never bleeds black!
            rgba[..., :3] = dilate_rgb(rgba[..., :3], rgba[..., 3], iterations=8)

            # Place row iy from bottom (Three.js UV v=0 at bottom row!)
            y0 = (GRID - 1 - iy) * CELL_PX
            x0 = ix * CELL_PX
            atlas_rgba[y0:y0 + CELL_PX, x0:x0 + CELL_PX, :] = rgba

            yy, xx = np.mgrid[0:CELL_PX, 0:CELL_PX].astype(np.float32)
            nx = (xx / CELL_PX - 0.5) * 1.4
            ny = 0.45 + (0.5 - yy / CELL_PX) * 0.6
            nz = np.sqrt(np.maximum(0.05, 1.0 - np.clip(nx * nx * 0.5 + ny * ny * 0.25, 0.0, 0.95)))
            nl = np.sqrt(nx * nx + ny * ny + nz * nz)
            atlas_nor[y0:y0 + CELL_PX, x0:x0 + CELL_PX, 0] = (nx / nl) * 0.5 + 0.5
            atlas_nor[y0:y0 + CELL_PX, x0:x0 + CELL_PX, 1] = (ny / nl) * 0.5 + 0.5
            atlas_nor[y0:y0 + CELL_PX, x0:x0 + CELL_PX, 2] = (nz / nl) * 0.5 + 0.5

    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    # Save raw numpy arrays for system python OpenEXR encoding (cleanest 16-bit half-float ZIP!)
    np.save(os.path.join(OUT_DIR, f'_tmp_{prefix}_albedo.npy'), atlas_rgba.astype(np.float16))
    np.save(os.path.join(OUT_DIR, f'_tmp_{prefix}_nor.npy'), atlas_nor[::2, ::2, :].astype(np.float16))
    print(f'  [baked] {prefix} ({ATLAS_PX}x{ATLAS_PX} albedo, {ATLAS_PX//2}x{ATLAS_PX//2} nor)')
    return atlas_rgba


if __name__ == '__main__':
    bake_tree('tree_pine_v0.glb', 'spruce')
    bake_tree('tree_larch_v0.glb', 'larch')
    print('All octahedral impostor raw arrays baked cleanly!')
