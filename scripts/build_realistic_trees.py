"""Build ultrarealistic slender botanical trees with BAKED RADIAL/HEIGHT VERTEX-COLOR AO
(`COLOR_0`) and 2-tier distance LODs in Blender 5.2:
  - public/assets/models/tree_pine_lod0.glb  (slender spruce trunk + 26 lush drooping bough tiers)
  - public/assets/models/tree_pine_lod1.glb  (10 simplified tiers for far chunks, ~75% fewer tris)
  - public/assets/models/tree_oak_lod0.glb   (forking oak trunk + full lush canopy clusters)
  - public/assets/models/tree_oak_lod1.glb   (simplified oak canopy for far chunks)

All GLBs normalized: minZ=0 (minY=0 in glTF) and total height=1.0 m.
Run: blender --background --python scripts/build_realistic_trees.py
"""

import math
import os
import random
import bpy
import bmesh
from mathutils import Matrix, Vector, Euler

ROOT = '/home/kuro/higt'
OUT_DIR = os.path.join(ROOT, 'public/assets/models')
BARK_FIR = os.path.join(ROOT, '.cache/polyhaven/bark_fir')
BARK_OAK = os.path.join(ROOT, '.cache/polyhaven/bark_oak')
FOLIAGE_DIR = os.path.join(ROOT, '.cache/foliage_rgba')

os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load_image(path: str, non_color: bool = False):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = 'Non-Color' if non_color else 'sRGB'
    img.pack()
    return img


def make_bark_material(name: str, bark_dir: str, rough_boost: float = 0.94, darken: float = 0.72):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Roughness'].default_value = rough_boost
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    diff_path = os.path.join(bark_dir, 'diff.jpg')
    nor_path = os.path.join(bark_dir, 'nor_gl.jpg')
    rough_path = os.path.join(bark_dir, 'rough.jpg')

    tex_diff = nt.nodes.new('ShaderNodeTexImage')
    tex_diff.image = load_image(diff_path, non_color=False)

    # Darken bark slightly for deep forest contrast against sunlit tarmac
    mix = nt.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs['Factor'].default_value = 1.0
    mix.inputs[7].default_value = (darken, darken * 0.96, darken * 0.92, 1.0)
    nt.links.new(tex_diff.outputs['Color'], mix.inputs[6])
    nt.links.new(mix.outputs[2], bsdf.inputs['Base Color'])

    if os.path.exists(nor_path):
        tex_nor = nt.nodes.new('ShaderNodeTexImage')
        tex_nor.image = load_image(nor_path, non_color=True)
        nor_map = nt.nodes.new('ShaderNodeNormalMap')
        nor_map.inputs['Strength'].default_value = 1.45
        nt.links.new(tex_nor.outputs['Color'], nor_map.inputs['Color'])
        nt.links.new(nor_map.outputs['Normal'], bsdf.inputs['Normal'])

    if os.path.exists(rough_path):
        tex_r = nt.nodes.new('ShaderNodeTexImage')
        tex_r.image = load_image(rough_path, non_color=True)
        nt.links.new(tex_r.outputs['Color'], bsdf.inputs['Roughness'])

    return mat


def make_foliage_material(name: str, rgba_path: str, nor_path: str, roughness: float = 0.86):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    if hasattr(mat, 'blend_method'):
        try:
            mat.blend_method = 'CLIP'
            mat.alpha_threshold = 0.45
        except Exception:
            pass
    if hasattr(mat, 'use_backface_culling'):
        mat.use_backface_culling = False

    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Roughness'].default_value = roughness
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = 0.25
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    tex_rgba = nt.nodes.new('ShaderNodeTexImage')
    tex_rgba.image = load_image(rgba_path, non_color=False)

    # Wire Vertex Color AO into Base Color so Blender's glTF exporter actually emits COLOR_0!
    vcol = nt.nodes.new('ShaderNodeVertexColor')
    vcol.layer_name = 'Col'
    mix_ao = nt.nodes.new('ShaderNodeMix')
    mix_ao.data_type = 'RGBA'
    mix_ao.blend_type = 'MULTIPLY'
    mix_ao.inputs['Factor'].default_value = 1.0
    nt.links.new(tex_rgba.outputs['Color'], mix_ao.inputs[6])
    nt.links.new(vcol.outputs['Color'], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs['Base Color'])

    math_gt = nt.nodes.new('ShaderNodeMath')
    math_gt.operation = 'GREATER_THAN'
    math_gt.inputs[1].default_value = 0.45
    nt.links.new(tex_rgba.outputs['Alpha'], math_gt.inputs[0])
    nt.links.new(math_gt.outputs['Value'], bsdf.inputs['Alpha'])

    if nor_path and os.path.exists(nor_path):
        tex_nor = nt.nodes.new('ShaderNodeTexImage')
        tex_nor.image = load_image(nor_path, non_color=True)
        nor_map = nt.nodes.new('ShaderNodeNormalMap')
        nor_map.inputs['Strength'].default_value = 0.72
        nt.links.new(tex_nor.outputs['Color'], nor_map.inputs['Color'])
        nt.links.new(nor_map.outputs['Normal'], bsdf.inputs['Normal'])

    return mat


def bake_volumetric_ao_colors(mesh: bpy.types.Mesh, crown_center: Vector, max_radius: float, min_z: float, max_z: float, inner_ao: float = 0.24):
    """Bake smooth radial + height Ambient Occlusion directly into COLOR_0 (`Col`).
    Inner trunk-side needles become deeply shadowed (~0.24) while sunlit outer tips glow (~1.0),
    recreating real raytraced forest tree volume at ZERO runtime GPU cost!"""
    if len(mesh.color_attributes) > 0:
        ca = mesh.color_attributes[0]
    else:
        ca = mesh.color_attributes.new(name='Col', type='BYTE_COLOR', domain='CORNER')

    z_span = max(1e-4, max_z - min_z)
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            p = mesh.vertices[vi].co
            rad_d = math.hypot(p.x - crown_center.x, p.y - crown_center.y)
            rad_t = min(1.0, max(0.0, rad_d / max(1e-4, max_radius)))
            h_t = min(1.0, max(0.0, (p.z - min_z) / z_span))

            ao = inner_ao + (1.0 - inner_ao) * (rad_t ** 0.72) * (0.44 + 0.56 * h_t)
            ao = max(0.18, min(1.0, ao))
            # Slightly warmer sunlit olive on outer tips, cooler dark evergreen inside shadow
            r = min(1.0, ao * (0.90 + 0.14 * rad_t))
            g = min(1.0, ao * (0.96 + 0.08 * rad_t))
            b = min(1.0, ao * (0.86 - 0.06 * rad_t))
            ca.data[li].color = (r, g, b, 1.0)


def add_tapered_tube(bm, uv_layer, points, radii, segs=7, v_scale=1.2, rng=None, flare=False):
    rings = []
    arc = 0.0
    prev_p = None
    for idx, (pt, rad) in enumerate(zip(points, radii)):
        if prev_p is not None:
            arc += (pt - prev_p).length
        prev_p = pt

        if idx == 0:
            tangent = (points[1] - points[0]).normalized()
        elif idx == len(points) - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[idx + 1] - points[idx - 1]).normalized()

        ref = Vector((0, 1, 0)) if abs(tangent.y) < 0.9 else Vector((1, 0, 0))
        side_a = tangent.cross(ref).normalized()
        side_b = tangent.cross(side_a).normalized()

        ring = []
        for s in range(segs):
            ang = (s / segs) * math.tau
            r_local = rad
            if flare and idx == 0:
                r_local *= 1.0 + 0.30 * math.cos(ang * 5.0) + 0.14 * math.sin(ang * 3.0)
            elif rng is not None and idx > 0:
                r_local *= 0.94 + rng.random() * 0.12
            offset = (side_a * math.cos(ang) + side_b * math.sin(ang)) * r_local
            ring.append(bm.verts.new(pt + offset))
        rings.append((ring, arc))

    for i in range(len(rings) - 1):
        r0, a0 = rings[i]
        r1, a1 = rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            u0, u1 = s / segs, (s + 1) / segs
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.smooth = True
                for loop, uv in zip(f.loops, [(u0, a0 * v_scale), (u1, a0 * v_scale), (u1, a1 * v_scale), (u0, a1 * v_scale)]):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass


def add_curved_frond(
    bm,
    uv_layer,
    origin: Vector,
    rot_mat: Matrix,
    width: float,
    length: float,
    droop: float = 0.24,
    v_fold: float = 0.18,
    twist: float = 0.0,
    segs_len: int = 3,
):
    grid = []
    for iy in range(segs_len + 1):
        tv = iy / segs_len
        y_local = tv * length
        z_arch = -droop * length * (tv ** 1.72) + 0.05 * length * math.sin(tv * math.pi)
        ang_twist = twist * tv
        ct, st = math.cos(ang_twist), math.sin(ang_twist)

        row = []
        for tu in [0.0, 0.5, 1.0]:
            x_base = (tu - 0.5) * width
            z_fold = abs(tu - 0.5) * 2.0 * v_fold * width * (0.4 + 0.6 * math.sin(tv * math.pi * 0.85))
            xr = x_base * ct - z_fold * st
            zr = x_base * st + z_fold * ct + z_arch
            row.append((bm.verts.new(origin + rot_mat @ Vector((xr, y_local, zr))), (tu, tv)))
        grid.append(row)

    for iy in range(segs_len):
        for ix in range(2):
            v00, uv00 = grid[iy][ix]
            v10, uv10 = grid[iy][ix + 1]
            v11, uv11 = grid[iy + 1][ix + 1]
            v01, uv01 = grid[iy + 1][ix]
            try:
                f = bm.faces.new((v00, v10, v11, v01))
                f.smooth = True
                for loop, uv in zip(f.loops, [uv00, uv10, uv11, uv01]):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass


def finalize_and_export(objs, dst_glb: str):
    # Compute exact vertex bounds from trunk base so every tree trunk always touches y=0!
    min_x = min_y = min_z = 1e9
    max_x = max_y = max_z = -1e9
    trunk_min_z = 1e9
    for obj in objs:
        for v in obj.data.vertices:
            wc = obj.matrix_world @ v.co
            min_x = min(min_x, wc.x); min_y = min(min_y, wc.y); min_z = min(min_z, wc.z)
            max_x = max(max_x, wc.x); max_y = max(max_y, wc.y); max_z = max(max_z, wc.z)
            if 'Trunk' in obj.name:
                trunk_min_z = min(trunk_min_z, wc.z)

    base_z = trunk_min_z if trunk_min_z < 1e8 else min_z
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    h = max(1e-5, max_z - base_z)
    scale = 1.0 / h

    for obj in objs:
        for v in obj.data.vertices:
            wc = obj.matrix_world @ v.co
            v.co = Vector(((wc.x - cx) * scale, (wc.y - cy) * scale, (wc.z - base_z) * scale))
        obj.matrix_world = Matrix.Identity(4)
        obj.data.update()

    total_tris = 0
    for obj in objs:
        obj.data.calc_loop_triangles()
        total_tris += len(obj.data.loop_triangles)

    bpy.ops.export_scene.gltf(
        filepath=dst_glb,
        export_format='GLB',
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
        export_image_format='WEBP',
        export_image_quality=82,
    )
    print(f'[exported] {os.path.basename(dst_glb)}: {total_tris:,} tris, {os.path.getsize(dst_glb)/1024:.1f} KB')


def build_spruce(dst_name: str, is_lod1: bool, seed: int = 42, crown_style: str = 'classic'):
    clear_scene()
    rng = random.Random(seed)

    bark_mat = make_bark_material('spruce_bark', BARK_FIR, rough_boost=0.95, darken=0.96)
    bough_mat = make_foliage_material(
        'spruce_boughs',
        os.path.join(FOLIAGE_DIR, 'spruce_bough_rgba.png'),
        os.path.join(FOLIAGE_DIR, 'spruce_bough_nor.png'),
        roughness=0.88,
    )

    bm_trunk = bmesh.new()
    uv_trunk = bm_trunk.loops.layers.uv.new('UVMap')
    if crown_style == 'tall_lean':
        height = 19.6
        sway_x, sway_y = 0.58, -0.28
        base_rad = 0.185
        start_t = 0.24
        env_width = 3.15
        env_pow = 0.72
        drop_prob = 0.18
        tier_base = 25
    elif crown_style == 'broad_skirt':
        height = 17.2
        sway_x, sway_y = -0.32, 0.26
        base_rad = 0.195
        start_t = 0.19
        env_width = 4.05
        env_pow = 0.84
        drop_prob = 0.12
        tier_base = 28
    else:
        height = 18.2
        sway_x, sway_y = 0.26, -0.18
        base_rad = 0.18
        start_t = 0.20
        env_width = 3.6
        env_pow = 0.78
        drop_prob = 0.14
        tier_base = 26

    trunk_pts, trunk_rads = [], []
    steps = 7 if is_lod1 else 13
    for i in range(steps + 1):
        t = i / steps
        z = t * height
        x = math.sin(t * math.pi * 1.15) * sway_x * t + math.sin(t * 7.2 + seed) * 0.06 * t
        y = math.sin(t * math.pi * 0.92) * sway_y * t + math.cos(t * 6.4 + seed) * 0.05 * t
        rad = base_rad * ((1.0 - t * 0.89) ** 1.04)
        if i == 0:
            rad *= 1.24
        elif i == 1:
            rad *= 1.06
        trunk_pts.append(Vector((x, y, z)))
        trunk_rads.append(max(0.02, rad))
    add_tapered_tube(bm_trunk, uv_trunk, trunk_pts, trunk_rads, segs=6 if is_lod1 else 8, v_scale=0.85, rng=rng, flare=not is_lod1)

    # Dead lower woody branch stubs along bare lower trunk (classic alpine Norway spruce!)
    if not is_lod1:
        n_stubs = 18 if crown_style == 'tall_lean' else 13
        stub_end_t = start_t + 0.04
        for stub_i in range(n_stubs):
            t = 0.06 + (stub_i / max(1, n_stubs)) * (stub_end_t - 0.06)
            z = t * height
            az = stub_i * 2.35 + rng.uniform(-0.35, 0.35)
            blen = rng.uniform(0.42, 1.08)
            p0 = Vector((math.sin(t * math.pi * 1.15) * sway_x * t, math.sin(t * math.pi * 0.92) * sway_y * t, z))
            p1 = p0 + Vector((math.cos(az) * blen, math.sin(az) * blen, -blen * 0.34))
            add_tapered_tube(bm_trunk, uv_trunk, [p0, p1], [0.028, 0.008], segs=4, v_scale=1.0)

    trunk_mesh = bpy.data.meshes.new('SpruceTrunk_early_unused')
    # (trunk finalized after primary woody branches are added below)

    bm_leaf = bmesh.new()
    uv_leaf = bm_leaf.loops.layers.uv.new('UVMap')
    tiers = 16 if is_lod1 else tier_base
    asym_dir = rng.uniform(0.0, math.tau)
    for tier in range(tiers):
        # Irregular vertical tier spacing breaks up sterile cone striping!
        jitter_t = rng.uniform(-0.016, 0.016) if not is_lod1 else 0.0
        t = min(0.96, max(start_t, start_t + (tier / max(1, tiers - 1)) * (0.96 - start_t) + jitter_t))
        z = t * height
        cx = math.sin(t * math.pi * 1.15) * sway_x * t
        cy = math.sin(t * math.pi * 0.92) * sway_y * t
        center = Vector((cx, cy, z))

        envelope = ((1.0 - t) ** env_pow) * env_width + 0.38
        if is_lod1:
            n_boughs = 7 if t < 0.62 else 5
        else:
            n_boughs = 9 if t < 0.44 else 7 if t < 0.74 else 5
        base_pitch = -0.40 + t * 0.60

        for b in range(n_boughs):
            # Organic bough drop-outs let sunlight punch through crowns for dappled asphalt shadows!
            if (not is_lod1) and t < 0.86 and rng.random() < drop_prob:
                continue
            az = (b / n_boughs) * math.tau + tier * 1.07 + rng.uniform(-0.28, 0.28)
            asym_bias = 1.0 + 0.22 * math.cos(az - asym_dir)
            blen = envelope * asym_bias * rng.uniform(0.76, 1.24)
            bwidth = blen * rng.uniform(0.68, 0.90)
            pitch = base_pitch + rng.uniform(-0.18, 0.16)
            roll = rng.uniform(-0.28, 0.28)
            origin = center + Vector((math.cos(az) * 0.11, math.sin(az) * 0.11, rng.uniform(-0.22, 0.22)))
            if (not is_lod1) and t < 0.62 and b % 2 == 0:
                limb_len = blen * rng.uniform(0.48, 0.72)
                limb_end = origin + Vector((math.cos(az) * limb_len, math.sin(az) * limb_len, math.sin(pitch) * limb_len * 0.5 - 0.18))
                limb_mid = origin.lerp(limb_end, 0.52) + Vector((0, 0, -0.08))
                add_tapered_tube(bm_trunk, uv_trunk, [origin, limb_mid, limb_end], [0.055 * (1.1 - t * 0.5), 0.032 * (1.1 - t * 0.5), 0.012], segs=4, v_scale=0.9)
            rot = Euler((pitch, roll, az - math.pi / 2), 'XYZ').to_matrix()
            add_curved_frond(
                bm_leaf,
                uv_leaf,
                origin,
                rot,
                width=bwidth,
                length=blen,
                droop=0.34 * (1.0 - t * 0.60),
                v_fold=0.22,
                twist=rng.uniform(-0.20, 0.20),
                segs_len=1 if is_lod1 else 2,
            )

            # Side cross-frond on lower/mid tiers in LOD0 for lush shaggy 3D depth
            if (not is_lod1) and t < 0.74 and rng.random() < 0.52:
                rot2 = Euler((pitch + 0.14, roll + rng.choice([-0.58, 0.58]), az - math.pi / 2), 'XYZ').to_matrix()
                add_curved_frond(
                    bm_leaf,
                    uv_leaf,
                    origin + Vector((0, 0, -0.07)),
                    rot2,
                    width=bwidth * 0.78,
                    length=blen * 0.82,
                    droop=0.28 * (1.0 - t * 0.6),
                    v_fold=0.14,
                    segs_len=1,
                )

    apex = trunk_pts[-1] - Vector((0, 0, 1.35))
    leader_forks = 2 if crown_style == 'broad_skirt' and not is_lod1 else 1
    for lf in range(leader_forks):
        lf_off = Vector((lf * 0.28 - 0.14 * (leader_forks - 1), lf * 0.16, -lf * 0.35))
        n_apex = 4 if is_lod1 else 5
        for k in range(n_apex):
            az = (k / n_apex) * math.tau + 0.3 + lf * 0.9
            rot = Euler((1.16, 0.0, az), 'XYZ').to_matrix()
            add_curved_frond(bm_leaf, uv_leaf, apex + lf_off, rot, width=0.92, length=1.95, droop=0.06, v_fold=0.2, segs_len=1)

    # Finalize trunk AFTER primary 3D woody branches are added inside the tier loop!
    trunk_mesh = bpy.data.meshes.new('SpruceTrunk')
    bm_trunk.to_mesh(trunk_mesh)
    bm_trunk.free()
    trunk_obj = bpy.data.objects.new('SpruceTrunk', trunk_mesh)
    trunk_obj.data.materials.append(bark_mat)
    bpy.context.scene.collection.objects.link(trunk_obj)

    leaf_mesh = bpy.data.meshes.new('SpruceFoliage')
    bm_leaf.to_mesh(leaf_mesh)
    bm_leaf.free()

    bake_volumetric_ao_colors(leaf_mesh, Vector((0, 0, height * 0.5)), max_radius=env_width, min_z=height * start_t, max_z=height, inner_ao=0.38)

    leaf_obj = bpy.data.objects.new('SpruceFoliage', leaf_mesh)
    leaf_obj.data.materials.append(bough_mat)
    bpy.context.scene.collection.objects.link(leaf_obj)

    finalize_and_export([trunk_obj, leaf_obj], os.path.join(OUT_DIR, dst_name))


def build_larch(dst_name: str, is_lod1: bool, seed: int = 77):
    """Graceful Golden Autumn Dolomite Larch (Larix decidua): airy drooping fiery-amber boughs,
    slender tapering reddish-brown trunk with visible 3D woody limbs, baked volumetric AO."""
    clear_scene()
    rng = random.Random(seed)

    bark_mat = make_bark_material('larch_bark', BARK_FIR, rough_boost=0.94, darken=0.88)
    bough_mat = make_foliage_material(
        'larch_boughs',
        os.path.join(FOLIAGE_DIR, 'larch_bough_rgba.png'),
        os.path.join(FOLIAGE_DIR, 'spruce_bough_nor.png'),
        roughness=0.86,
    )

    bm_trunk = bmesh.new()
    uv_trunk = bm_trunk.loops.layers.uv.new('UVMap')
    bm_leaf = bmesh.new()
    uv_leaf = bm_leaf.loops.layers.uv.new('UVMap')

    height = 17.6 if seed == 77 else 19.0
    sway_x = 0.42 if seed == 77 else -0.52
    sway_y = -0.22 if seed == 77 else 0.28
    base_rad = 0.17
    start_t = 0.22
    env_width = 3.55 if seed == 77 else 3.10

    trunk_pts, trunk_rads = [], []
    steps = 7 if is_lod1 else 13
    for i in range(steps + 1):
        t = i / steps
        z = t * height
        x = math.sin(t * math.pi * 1.1) * sway_x * t + math.sin(t * 6.8 + seed) * 0.08 * t
        y = math.sin(t * math.pi * 0.9) * sway_y * t
        rad = base_rad * ((1.0 - t * 0.89) ** 1.05)
        if i == 0:
            rad *= 1.24
        elif i == 1:
            rad *= 1.05
        trunk_pts.append(Vector((x, y, z)))
        trunk_rads.append(max(0.018, rad))
    add_tapered_tube(bm_trunk, uv_trunk, trunk_pts, trunk_rads, segs=6 if is_lod1 else 8, v_scale=0.85, rng=rng, flare=not is_lod1)

    tiers = 14 if is_lod1 else 23
    for tier in range(tiers):
        jitter_t = rng.uniform(-0.015, 0.015) if not is_lod1 else 0.0
        t = min(0.95, max(start_t, start_t + (tier / max(1, tiers - 1)) * (0.95 - start_t) + jitter_t))
        z = t * height
        cx = math.sin(t * math.pi * 1.1) * sway_x * t
        cy = math.sin(t * math.pi * 0.9) * sway_y * t
        center = Vector((cx, cy, z))
        envelope = ((1.0 - t) ** 0.72) * env_width + 0.34
        n_boughs = (6 if t < 0.65 else 4) if is_lod1 else (8 if t < 0.45 else 6 if t < 0.75 else 4)
        base_pitch = -0.34 + t * 0.54

        for b in range(n_boughs):
            if (not is_lod1) and t < 0.84 and rng.random() < 0.16:
                continue
            az = (b / n_boughs) * math.tau + tier * 1.13 + rng.uniform(-0.30, 0.30)
            blen = envelope * rng.uniform(0.78, 1.22)
            bwidth = blen * rng.uniform(0.60, 0.82)
            pitch = base_pitch + rng.uniform(-0.16, 0.16)
            origin = center + Vector((math.cos(az) * 0.09, math.sin(az) * 0.09, rng.uniform(-0.18, 0.18)))
            if (not is_lod1) and t < 0.64 and b % 2 == 0:
                limb_len = blen * rng.uniform(0.50, 0.74)
                limb_end = origin + Vector((math.cos(az) * limb_len, math.sin(az) * limb_len, math.sin(pitch) * limb_len * 0.45 - 0.16))
                add_tapered_tube(bm_trunk, uv_trunk, [origin, origin.lerp(limb_end, 0.55) + Vector((0, 0, -0.10)), limb_end], [0.048 * (1.05 - t * 0.5), 0.026 * (1.05 - t * 0.5), 0.010], segs=4, v_scale=0.9)
            rot = Euler((pitch, rng.uniform(-0.24, 0.24), az - math.pi / 2), 'XYZ').to_matrix()
            add_curved_frond(
                bm_leaf, uv_leaf, origin, rot, width=bwidth, length=blen,
                droop=0.38 * (1.0 - t * 0.55), v_fold=0.18, twist=rng.uniform(-0.2, 0.2),
                segs_len=1 if is_lod1 else 2,
            )

    apex = trunk_pts[-1] - Vector((0, 0, 1.2))
    for k in range(3 if is_lod1 else 5):
        az = (k / (3.0 if is_lod1 else 5.0)) * math.tau + 0.4
        rot = Euler((1.16, 0.0, az), 'XYZ').to_matrix()
        add_curved_frond(bm_leaf, uv_leaf, apex, rot, width=0.82, length=1.8, droop=0.05, v_fold=0.18, segs_len=1)

    trunk_mesh = bpy.data.meshes.new('LarchTrunk')
    bm_trunk.to_mesh(trunk_mesh)
    bm_trunk.free()
    trunk_obj = bpy.data.objects.new('LarchTrunk', trunk_mesh)
    trunk_obj.data.materials.append(bark_mat)
    bpy.context.scene.collection.objects.link(trunk_obj)

    leaf_mesh = bpy.data.meshes.new('LarchFoliage')
    bm_leaf.to_mesh(leaf_mesh)
    bm_leaf.free()
    bake_volumetric_ao_colors(leaf_mesh, Vector((0, 0, height * 0.5)), max_radius=env_width, min_z=height * start_t, max_z=height, inner_ao=0.44)
    leaf_obj = bpy.data.objects.new('LarchFoliage', leaf_mesh)
    leaf_obj.data.materials.append(bough_mat)
    bpy.context.scene.collection.objects.link(leaf_obj)

    finalize_and_export([trunk_obj, leaf_obj], os.path.join(OUT_DIR, dst_name))


def build_oak(dst_name: str, is_lod1: bool):
    clear_scene()
    rng = random.Random(108)

    bark_mat = make_bark_material('oak_bark', BARK_OAK, rough_boost=0.95, darken=0.74)
    leaf_mat = make_foliage_material(
        'oak_leaves',
        os.path.join(FOLIAGE_DIR, 'oak_bough_rgba.png'),
        os.path.join(FOLIAGE_DIR, 'oak_bough_nor.png'),
        roughness=0.84,
    )

    bm_trunk = bmesh.new()
    uv_trunk = bm_trunk.loops.layers.uv.new('UVMap')

    trunk_pts = [Vector((0, 0, 0)), Vector((0.08, -0.04, 1.3)), Vector((0.18, 0.06, 2.7)), Vector((0.12, 0.14, 3.85))]
    trunk_rads = [0.46, 0.34, 0.28, 0.22]
    add_tapered_tube(bm_trunk, uv_trunk, trunk_pts, trunk_rads, segs=5 if is_lod1 else 8, v_scale=0.65, rng=rng, flare=not is_lod1)

    crown_anchors = []
    fork_base = trunk_pts[-1] - Vector((0, 0, 0.4))
    n_limbs = 5
    for i in range(n_limbs):
        az = (i / n_limbs) * math.tau + rng.uniform(-0.22, 0.22)
        elev = rng.uniform(0.55, 0.92)
        limb_len = rng.uniform(3.4, 4.5)
        dir_v = Vector((math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)))
        p0 = fork_base + Vector((math.cos(az) * 0.14, math.sin(az) * 0.14, rng.uniform(-0.25, 0.35)))
        p1 = p0 + dir_v * (limb_len * 0.48) + Vector((0, 0, 0.25))
        p2 = p0 + dir_v * limb_len
        add_tapered_tube(bm_trunk, uv_trunk, [p0, p1, p2], [0.18, 0.12, 0.06], segs=4 if is_lod1 else 6, v_scale=0.7)
        crown_anchors.append((p2, rng.uniform(2.5, 3.2)))
        if not is_lod1:
            crown_anchors.append((p1.lerp(p2, 0.55), rng.uniform(2.2, 2.8)))
            for j in range(2):
                sub_az = az + (j * 2 - 1) * rng.uniform(0.45, 0.85)
                sub_elev = rng.uniform(0.28, 0.82)
                sub_len = rng.uniform(2.0, 2.9)
                sdir = Vector((math.cos(sub_az) * math.cos(sub_elev), math.sin(sub_az) * math.cos(sub_elev), math.sin(sub_elev)))
                sp0 = p1.lerp(p2, rng.uniform(0.25, 0.65))
                sp2 = sp0 + sdir * sub_len
                add_tapered_tube(bm_trunk, uv_trunk, [sp0, sp0.lerp(sp2, 0.55), sp2], [0.09, 0.05, 0.025], segs=4, v_scale=0.8)
                crown_anchors.append((sp2, rng.uniform(2.0, 2.7)))

    top_pts = [trunk_pts[-1], trunk_pts[-1] + Vector((-0.25, 0.18, 2.2)), trunk_pts[-1] + Vector((0.08, -0.1, 4.4))]
    add_tapered_tube(bm_trunk, uv_trunk, top_pts, [0.20, 0.12, 0.05], segs=4 if is_lod1 else 6, v_scale=0.7)
    crown_anchors.append((top_pts[-1], 3.3))

    trunk_mesh = bpy.data.meshes.new('OakTrunk')
    bm_trunk.to_mesh(trunk_mesh)
    bm_trunk.free()
    trunk_obj = bpy.data.objects.new('OakTrunk', trunk_mesh)
    trunk_obj.data.materials.append(bark_mat)
    bpy.context.scene.collection.objects.link(trunk_obj)

    bm_leaf = bmesh.new()
    uv_leaf = bm_leaf.loops.layers.uv.new('UVMap')
    cards_per_anchor = 5 if is_lod1 else 9
    for anchor, cluster_r in crown_anchors:
        for k in range(cards_per_anchor):
            az = (k / cards_per_anchor) * math.tau + rng.uniform(-0.35, 0.35)
            pitch = rng.uniform(-0.35, 0.95)
            roll = rng.uniform(-0.85, 0.85)
            rad_off = rng.uniform(0.0, cluster_r * 0.35)
            origin = anchor + Vector((math.cos(az) * rad_off, math.sin(az) * rad_off, rng.uniform(-0.4, 0.6)))
            w = cluster_r * rng.uniform(0.85, 1.22)
            l = cluster_r * rng.uniform(0.95, 1.34)
            rot = Euler((pitch, roll, az), 'XYZ').to_matrix()
            add_curved_frond(bm_leaf, uv_leaf, origin, rot, width=w, length=l, droop=0.14, v_fold=0.22, segs_len=1 if is_lod1 else 2)

    leaf_mesh = bpy.data.meshes.new('OakFoliage')
    bm_leaf.to_mesh(leaf_mesh)
    bm_leaf.free()

    bake_volumetric_ao_colors(leaf_mesh, Vector((0, 0, 6.2)), max_radius=5.4, min_z=3.2, max_z=11.0, inner_ao=0.42)

    leaf_obj = bpy.data.objects.new('OakFoliage', leaf_mesh)
    leaf_obj.data.materials.append(leaf_mat)
    bpy.context.scene.collection.objects.link(leaf_obj)

    finalize_and_export([trunk_obj, leaf_obj], os.path.join(OUT_DIR, dst_name))


if __name__ == '__main__':
    build_spruce('tree_pine_v0.glb', is_lod1=False, seed=42, crown_style='classic')
    build_spruce('tree_pine_v1.glb', is_lod1=False, seed=137, crown_style='tall_lean')
    build_spruce('tree_pine_v2.glb', is_lod1=False, seed=311, crown_style='broad_skirt')
    build_spruce('tree_pine_lod1.glb', is_lod1=True, seed=42, crown_style='classic')
    build_larch('tree_larch_v0.glb', is_lod1=False, seed=77)
    build_larch('tree_larch_v1.glb', is_lod1=False, seed=219)
    build_larch('tree_larch_lod1.glb', is_lod1=True, seed=77)
    build_oak('tree_oak_lod0.glb', is_lod1=False)
    build_oak('tree_oak_lod1.glb', is_lod1=True)
    print('All slender vertex-AO asymmetrical spruce, golden larch, and oak LOD trees exported cleanly.')
