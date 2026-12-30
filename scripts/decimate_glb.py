"""Headless Blender 5.2 script: decimate heavy Tripo GLBs, normalize base pivot to Y=0
and height to 1.0 m, resize packed textures to max 512px, and export lightweight WebP GLBs.

Usage:
  blender --background --python scripts/decimate_glb.py -- <src_glb> <dst_glb> <target_tris> [max_tex_size]
"""

import os
import sys
import bpy
from mathutils import Vector

argv = sys.argv
if '--' not in argv:
    raise SystemExit('Expected arguments after --')
args = argv[argv.index('--') + 1:]
src_glb = args[0]
dst_glb = args[1]
target_tris = int(args[2])
max_tex = int(args[3]) if len(args) > 3 else 512

os.makedirs(os.path.dirname(dst_glb), exist_ok=True)

# Clean scene
bpy.ops.wm.read_factory_settings(use_empty=True)

# Import Tripo GLB
bpy.ops.import_scene.gltf(filepath=src_glb)

mesh_objs = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
if not mesh_objs:
    raise RuntimeError(f'No mesh objects found in {src_glb}')

bpy.ops.object.select_all(action='DESELECT')
for obj in mesh_objs:
    obj.select_set(True)
bpy.context.view_layer.objects.active = mesh_objs[0]

if len(mesh_objs) > 1:
    bpy.ops.object.join()

obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# Compute current world bounding box in Blender Z-up coordinates
# Note: glTF importer converts glTF Y-up -> Blender Z-up automatically, and exporter converts back.
corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
min_x = min(c.x for c in corners)
max_x = max(c.x for c in corners)
min_y = min(c.y for c in corners)
max_y = max(c.y for c in corners)
min_z = min(c.z for c in corners)
max_z = max(c.z for c in corners)

height = max_z - min_z
if height <= 1e-6:
    raise RuntimeError(f'Degenerate height for {src_glb}')

cx = 0.5 * (min_x + max_x)
cy = 0.5 * (min_y + max_y)

# Shift so XY centered and bottom (min_z) sits at Z=0 (becomes Y=0 in glTF!)
obj.location = Vector((-cx, -cy, -min_z))
bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

# Normalize height to 1.0 unit
scale_factor = 1.0 / height
obj.scale = Vector((scale_factor, scale_factor, scale_factor))
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

# Measure current triangle count
deps = bpy.context.evaluated_depsgraph_get()
obj_eval = obj.evaluated_get(deps)
mesh_data = obj.data
mesh_data.calc_loop_triangles()
current_tris = len(mesh_data.loop_triangles)
ratio = max(0.0001, min(1.0, target_tris / max(1, current_tris)))
print(f'[decimate] {os.path.basename(src_glb)}: {current_tris:,} -> target {target_tris:,} (ratio={ratio:.6f})')

# Apply decimate modifier
mod = obj.modifiers.new(name='Decimate', type='DECIMATE')
mod.decimate_type = 'COLLAPSE'
mod.ratio = ratio
mod.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier=mod.name)

# Ensure opaque materials and clean rough/metal defaults
for mat in bpy.data.materials:
    if hasattr(mat, 'blend_method'):
        try:
            mat.blend_method = 'OPAQUE'
        except Exception:
            pass
    if mat.use_nodes and mat.node_tree:
        # Remove alpha link if accidentally plugged from Tripo RGB image
        for node in mat.node_tree.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                alpha_in = node.inputs.get('Alpha')
                if alpha_in and not alpha_in.is_linked:
                    alpha_in.default_value = 1.0

# Resize all textures to max_tex x max_tex
for img in bpy.data.images:
    w, h = img.size[0], img.size[1]
    if w > max_tex or h > max_tex:
        scale = max_tex / max(w, h)
        nw = max(4, int(round(w * scale)))
        nh = max(4, int(round(h * scale)))
        print(f'[texture] {img.name}: {w}x{h} -> {nw}x{nh}')
        img.scale(nw, nh)
        try:
            img.pack()
        except Exception as e:
            print(f'[warn] could not pack {img.name}: {e}')

# Verify final bounds and tri count
obj.data.calc_loop_triangles()
final_tris = len(obj.data.loop_triangles)
fc = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
fmin_z = min(c.z for c in fc)
fmax_z = max(c.z for c in fc)
print(f'[result] {os.path.basename(dst_glb)}: tris={final_tris:,}, height={fmax_z - fmin_z:.4f}, minZ={fmin_z:.4f}')

# Export GLB with WebP textures (fallback to JPEG if unsupported)
try:
    bpy.ops.export_scene.gltf(
        filepath=dst_glb,
        export_format='GLB',
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
        export_image_format='WEBP',
        export_image_quality=80,
    )
except TypeError:
    bpy.ops.export_scene.gltf(
        filepath=dst_glb,
        export_format='GLB',
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
        export_image_format='JPEG',
        export_jpeg_quality=80,
    )

size_kb = os.path.getsize(dst_glb) / 1024
print(f'[exported] {dst_glb} ({size_kb:.1f} KB)')
