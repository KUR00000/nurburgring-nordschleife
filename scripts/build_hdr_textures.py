"""Convert all surface PBR maps to genuine 16-bit half-float Linear OpenEXR (.exr)
HDR textures AND synthesize a crisp 4-strain botanical Grass Blade HDR Atlas + Normal Map:
  - public/assets/hdr_textures/*.exr  (ZIP_COMPRESSION, 16-bit half float, linear HDR)
  - grass_strains_atlas.exr (1024x1024 RGBA half-float, 4 vertical strains, HDR dew/seed tips)
  - grass_strains_nor.exr   (1024x1024 RGB half-float tangent-space normal map)

Strains in grass_strains_atlas.exr (u = 0..0.25, 0.25..0.5, 0.5..0.75, 0.75..1.0):
  0: Lush Alpine Meadow Fescue (deep emerald-olive, veined blades, dark root thatch)
  1: Tall Golden Wild Oat / Rye (olive-to-amber stalks + feathery backlit golden seedheads)
  2: Broad Forest Sedge (wider dark-moss arching blades with central midrib crease)
  3: Dry Alpine Bentgrass (warm honey-ochre sun-cured mountain blades)

Run: python3 scripts/build_hdr_textures.py
"""

import math
import os
import numpy as np
import OpenEXR
import Imath
from PIL import Image

ROOT = '/home/kuro/higt'
SRC_TEX = os.path.join(ROOT, 'public/assets/textures')
OUT_DIR = os.path.join(ROOT, 'public/assets/hdr_textures')
os.makedirs(OUT_DIR, exist_ok=True)


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)


def expand_hdr_highlights(lin_rgb: np.ndarray, knee: float = 0.60, boost: float = 1.25) -> np.ndarray:
    """Smoothly expand upper specular/mineral/dew reflectance values above 1.0 linear float."""
    over = np.maximum(0.0, lin_rgb - knee)
    return (lin_rgb + (over ** 2) * boost).astype(np.float32)


def save_exr(path: str, arr: np.ndarray) -> None:
    """Save HxWxC float32 numpy array as 16-bit half-float ZIP-compressed OpenEXR."""
    h, w, c = arr.shape
    f16 = np.ascontiguousarray(arr.astype(np.float16))
    half_pt = Imath.PixelType(Imath.PixelType.HALF)
    header = OpenEXR.Header(w, h)
    header['compression'] = Imath.Compression(Imath.Compression.ZIP_COMPRESSION)
    if c == 4:
        header['channels'] = {
            'R': Imath.Channel(half_pt),
            'G': Imath.Channel(half_pt),
            'B': Imath.Channel(half_pt),
            'A': Imath.Channel(half_pt),
        }
        data = {
            'R': f16[:, :, 0].tobytes(),
            'G': f16[:, :, 1].tobytes(),
            'B': f16[:, :, 2].tobytes(),
            'A': f16[:, :, 3].tobytes(),
        }
    elif c == 3:
        header['channels'] = {
            'R': Imath.Channel(half_pt),
            'G': Imath.Channel(half_pt),
            'B': Imath.Channel(half_pt),
        }
        data = {
            'R': f16[:, :, 0].tobytes(),
            'G': f16[:, :, 1].tobytes(),
            'B': f16[:, :, 2].tobytes(),
        }
    else:
        raise ValueError(f'Unsupported channel count: {c}')

    out = OpenEXR.OutputFile(path, header)
    try:
        out.writePixels(data)
    finally:
        out.close()

    kb = os.path.getsize(path) / 1024.0
    print(
        f'  [exr] {os.path.basename(path):28s} {w}x{h}x{c}  '
        f'min={arr.min():.3f} max={arr.max():.3f}  {kb:6.1f} KB'
    )


def convert_surface_map(src_name: str, dst_name: str, size: int, is_albedo: bool, hdr_boost: float = 1.20) -> None:
    src_path = os.path.join(SRC_TEX, src_name)
    img = Image.open(src_path).convert('RGB')
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if is_albedo:
        arr = srgb_to_linear(arr)
        arr = expand_hdr_highlights(arr, knee=0.55, boost=hdr_boost)
    save_exr(os.path.join(OUT_DIR, dst_name), arr)


def dilate_rgb_into_transparent(rgb: np.ndarray, alpha: np.ndarray, iterations: int = 18) -> np.ndarray:
    """Propagate valid blade RGB outward into transparent pixels to kill dark/white fringes."""
    out = rgb.copy()
    mask = alpha > 0.12
    for _ in range(iterations):
        if mask.all():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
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


def build_grass_strains_atlas(size: int = 1024) -> None:
    """Synthesize 5 high-detail botanical grass/wildflower strains + matching cylindrical vein normal map."""
    print('\n=== Generating 5-Strain HDR Botanical Grass + Wildflower Atlas (1280x1024 EXR) ===')
    rng = np.random.default_rng(2026)

    q_w = size // 4  # 256 px per strain
    total_w = q_w * 5  # 1280 px total
    atlas_rgb = np.zeros((size, total_w, 3), dtype=np.float32)
    atlas_a = np.zeros((size, total_w), dtype=np.float32)
    atlas_h = np.zeros((size, total_w), dtype=np.float32)

    # Strain palettes in LINEAR RGB (root_dark, mid_body, tip_sunlit_hdr)
    strains = [
        # 0: Lush Alpine Meadow Fescue (rich emerald-olive, bright sunlit tips)
        {
            'name': 'fescue',
            'n_blades': 44,
            'width_range': (6.5, 13.0),
            'height_range': (0.58, 0.96),
            'bend_range': (-0.42, 0.42),
            'root_col': np.array([0.022, 0.036, 0.008], dtype=np.float32),
            'mid_col': np.array([0.088, 0.148, 0.024], dtype=np.float32),
            'tip_col': np.array([0.34, 0.46, 0.09], dtype=np.float32),
            'hdr_tip': 1.24,
            'seedheads': False,
        },
        # 1: Tall Golden Wild Oat / Rye (olive-amber stalks + feathery glowing golden seed plumes!)
        {
            'name': 'wild_oat',
            'n_blades': 34,
            'width_range': (4.2, 8.8),
            'height_range': (0.66, 0.99),
            'bend_range': (-0.36, 0.36),
            'root_col': np.array([0.042, 0.048, 0.010], dtype=np.float32),
            'mid_col': np.array([0.165, 0.185, 0.032], dtype=np.float32),
            'tip_col': np.array([0.78, 0.58, 0.14], dtype=np.float32),
            'hdr_tip': 1.52,
            'seedheads': True,
        },
        # 2: Broad Forest Sedge (wider dark-moss arching blades with strong central midrib)
        {
            'name': 'forest_sedge',
            'n_blades': 30,
            'width_range': (10.5, 19.0),
            'height_range': (0.52, 0.90),
            'bend_range': (-0.52, 0.52),
            'root_col': np.array([0.016, 0.026, 0.006], dtype=np.float32),
            'mid_col': np.array([0.056, 0.105, 0.018], dtype=np.float32),
            'tip_col': np.array([0.22, 0.33, 0.06], dtype=np.float32),
            'hdr_tip': 1.12,
            'seedheads': False,
        },
        # 3: Dry Alpine Bentgrass (warm honey-ochre sun-cured mountain grass tufts)
        {
            'name': 'dry_bent',
            'n_blades': 46,
            'width_range': (4.8, 10.2),
            'height_range': (0.48, 0.88),
            'bend_range': (-0.48, 0.48),
            'root_col': np.array([0.048, 0.032, 0.009], dtype=np.float32),
            'mid_col': np.array([0.22, 0.16, 0.038], dtype=np.float32),
            'tip_col': np.array([0.66, 0.48, 0.14], dtype=np.float32),
            'hdr_tip': 1.38,
            'seedheads': False,
            'wildflowers': False,
        },
        # 4: Alpine Daisy & Golden Buttercup Wildflower Clover
        {
            'name': 'wildflower',
            'n_blades': 34,
            'width_range': (6.5, 13.5),
            'height_range': (0.42, 0.78),
            'bend_range': (-0.44, 0.44),
            'root_col': np.array([0.020, 0.038, 0.008], dtype=np.float32),
            'mid_col': np.array([0.072, 0.135, 0.020], dtype=np.float32),
            'tip_col': np.array([0.24, 0.36, 0.06], dtype=np.float32),
            'hdr_tip': 1.15,
            'seedheads': False,
            'wildflowers': True,
        },
    ]

    ys = np.arange(size, dtype=np.float32)
    # Row 0 in EXR = top of image; flip later so v=0 (base) sits cleanly at image bottom (Three.js UV v=0)
    v_grid = 1.0 - (ys / (size - 1.0))  # 1 at top row, 0 at bottom row

    for s_idx, cfg in enumerate(strains):
        x0 = s_idx * q_w
        q_rgb = np.zeros((size, q_w, 3), dtype=np.float32)
        q_a = np.zeros((size, q_w), dtype=np.float32)
        q_h = np.zeros((size, q_w), dtype=np.float32)
        q_z = np.full((size, q_w), -1.0, dtype=np.float32)

        xs = np.arange(q_w, dtype=np.float32)

        for b in range(cfg['n_blades']):
            base_x = rng.uniform(q_w * 0.14, q_w * 0.86)
            base_w = rng.uniform(*cfg['width_range'])
            b_height = rng.uniform(*cfg['height_range'])
            bend = rng.uniform(*cfg['bend_range']) * q_w * 0.58
            curl = rng.uniform(-0.18, 0.18) * q_w * 0.25
            depth = float(b) / cfg['n_blades'] + rng.uniform(-0.08, 0.08)
            hue_jitter = np.array([
                rng.uniform(0.84, 1.18),
                rng.uniform(0.86, 1.15),
                rng.uniform(0.80, 1.18),
            ], dtype=np.float32)
            vein_freq = rng.uniform(2.5, 4.5)
            serration = rng.uniform(0.0, 0.08)

            # Normalized parameter along blade [0..1]
            t = v_grid / b_height
            valid_t = (t >= 0.0) & (t <= 1.0)
            tc = np.clip(t, 0.0, 1.0)

            # Centerline curve (quadratic bend + subtle organic S-wave)
            cx = base_x + bend * (tc ** 1.75) + curl * np.sin(tc * math.pi * 1.4)
            # Taper sharply near tip, slightly thicker collar at stem base
            half_w = base_w * 0.5 * ((1.0 - tc ** 1.18) ** 0.72) * (1.0 + serration * np.sin(tc * 28.0))
            half_w = np.maximum(half_w, 0.35 * (1.0 - tc))

            dx = xs[None, :] - cx[:, None]
            abs_dx = np.abs(dx)
            hw2d = half_w[:, None]
            t2d = tc[:, None]

            # Anti-aliased blade silhouette
            edge_dist = hw2d - abs_dx
            alpha_b = np.clip(edge_dist / 1.15 + 0.5, 0.0, 1.0) * valid_t[:, None]

            # Signed cross-section [-1..1] for midrib crease & parallel vascular veins
            u_blade = np.clip(dx / np.maximum(hw2d, 1e-4), -1.0, 1.0)
            midrib = np.exp(-(u_blade ** 2) * 28.0)
            veins = 0.5 + 0.5 * np.cos(u_blade * math.pi * vein_freq)
            blade_height = (1.0 - np.abs(u_blade) ** 1.4) * 0.65 - midrib * 0.22 + veins * 0.14

            # Smooth longitudinal color gradient + micro mottling + dew-sheen tips
            t_low = np.clip(t2d / 0.52, 0.0, 1.0)[..., None]
            t_high = np.clip((t2d - 0.38) / 0.62, 0.0, 1.0)[..., None]
            col = cfg['root_col'] * (1.0 - t_low) + cfg['mid_col'] * t_low
            col = col * (1.0 - t_high ** 1.35) + cfg['tip_col'] * (t_high ** 1.35)

            # Organic shading: deeper root thatch, brighter midrib & veins, slight blade layering shadow
            shade = (
                (0.50 + 0.50 * np.clip(t2d / 0.25, 0.0, 1.0))
                * (0.82 + 0.26 * veins)
                * (0.88 + 0.22 * midrib)
                * (0.68 + 0.42 * np.clip(depth, 0.0, 1.0))
            )
            # Subtle HDR highlight boost on sunlit blade tips (dew/wax cuticle glint!)
            tip_hdr = 1.0 + (cfg['hdr_tip'] - 1.0) * (np.clip((t2d - 0.65) / 0.35, 0.0, 1.0) ** 1.6)
            col = col * hue_jitter * (shade * tip_hdr)[..., None]

            # Composite blade in front of previously drawn blades if closer in depth
            write_mask = (alpha_b > 0.08) & (depth >= q_z - 0.04)
            blend = np.where(write_mask, alpha_b, 0.0)
            q_rgb = q_rgb * (1.0 - blend[..., None]) + col * blend[..., None]
            q_a = np.maximum(q_a, alpha_b)
            q_h = np.where(write_mask, np.clip(blade_height, 0.0, 1.0) * 0.8 + depth * 0.2, q_h)
            q_z = np.where(alpha_b > 0.5, depth, q_z)

            # Feathery backlit golden seedheads for Strain 1 (Wild Oat / Rye!)
            if cfg['seedheads'] and b % 2 == 0 and b_height > 0.72:
                for k in range(11):
                    st = 0.68 + (k / 10.0) * 0.31
                    scx = base_x + bend * (st ** 1.75) + curl * math.sin(st * math.pi * 1.4)
                    scy = (1.0 - st * b_height) * (size - 1.0)
                    side = -1.0 if k % 2 == 0 else 1.0
                    # Small angled grainlet ellipse
                    g_dx = side * (3.5 + (1.0 - k / 10.0) * 5.0)
                    g_dy = -4.5
                    rx = rng.uniform(3.2, 5.2)
                    ry = rng.uniform(7.5, 11.5)
                    ex = (xs[None, :] - (scx + g_dx)) / rx
                    ey = (ys[:, None] - (scy + g_dy)) / ry
                    g_mask = np.clip(1.0 - (ex ** 2 + ey ** 2), 0.0, 1.0) ** 0.55
                    grain_col = np.array([0.85, 0.62, 0.16], dtype=np.float32) * (1.15 + rng.uniform(0.0, 0.45))
                    gw = g_mask > 0.1
                    q_rgb = np.where(gw[..., None], q_rgb * (1.0 - g_mask[..., None]) + grain_col * g_mask[..., None], q_rgb)
                    q_a = np.maximum(q_a, g_mask * 0.96)
                    q_h = np.where(gw, np.maximum(q_h, 0.75 * g_mask), q_h)

        # Delicate alpine oxeye daisies & golden buttercups atop Strain 4!
        if cfg.get('wildflowers'):
            n_flowers = 16
            for fi in range(n_flowers):
                fx = rng.uniform(q_w * 0.18, q_w * 0.82)
                fh = rng.uniform(0.46, 0.86)
                fy = (1.0 - fh) * (size - 1.0)
                is_daisy = (fi % 3 != 0)
                # Slender green flower stem down to soil
                stem_bend = rng.uniform(-18, 18)
                t_stem = v_grid / fh
                v_stem = (t_stem >= 0.0) & (t_stem <= 1.0)
                scx = fx + stem_bend * ((1.0 - np.clip(t_stem, 0, 1)) ** 1.4)
                sd = np.abs(xs[None, :] - scx[:, None])
                sa = np.clip((1.8 - sd) / 1.0 + 0.5, 0.0, 1.0) * v_stem[:, None]
                sw = sa > 0.15
                stem_col = np.array([0.075, 0.135, 0.020], dtype=np.float32)
                q_rgb = np.where(sw[..., None], q_rgb * (1.0 - sa[..., None]) + stem_col * sa[..., None], q_rgb)
                q_a = np.maximum(q_a, sa)
                # Radial petals
                rad_p = rng.uniform(11.0, 17.5) if is_daisy else rng.uniform(8.0, 13.0)
                dx_f = xs[None, :] - fx
                dy_f = ys[:, None] - fy
                dist_f = np.sqrt(dx_f ** 2 + dy_f ** 2)
                ang_f = np.arctan2(dy_f, dx_f)
                n_petals = 9 if is_daisy else 5
                petal_r = rad_p * (0.58 + 0.42 * np.abs(np.cos(ang_f * n_petals * 0.5)))
                p_mask = np.clip((petal_r - dist_f) / 1.8, 0.0, 1.0)
                c_mask = np.clip((rad_p * 0.36 - dist_f) / 1.5, 0.0, 1.0)
                petal_col = (
                    np.array([1.22, 1.18, 1.06], dtype=np.float32)
                    if is_daisy
                    else np.array([1.36, 0.88, 0.08], dtype=np.float32)
                )
                center_col = np.array([1.28, 0.72, 0.06], dtype=np.float32)
                pw = p_mask > 0.05
                cw = c_mask > 0.05
                q_rgb = np.where(pw[..., None], q_rgb * (1.0 - p_mask[..., None]) + petal_col * p_mask[..., None], q_rgb)
                q_rgb = np.where(cw[..., None], q_rgb * (1.0 - c_mask[..., None]) + center_col * c_mask[..., None], q_rgb)
                q_a = np.maximum(q_a, np.maximum(p_mask, c_mask))
                q_h = np.where(pw, np.maximum(q_h, 0.85), q_h)

        # Dilate valid blade colors into transparent border so mipmaps & alphaTest NEVER show fringes
        q_rgb = dilate_rgb_into_transparent(q_rgb, q_a, iterations=20)
        atlas_rgb[:, x0:x0 + q_w, :] = q_rgb
        atlas_a[:, x0:x0 + q_w] = q_a
        atlas_h[:, x0:x0 + q_w] = q_h

    # Derive crisp tangent-space normal map from cylindrical blade + vein pseudo-height
    dy_h = np.gradient(atlas_h, axis=0) * -2.6
    dx_h = np.gradient(atlas_h, axis=1) * -2.6
    nz = np.ones_like(atlas_h)
    norm_len = np.sqrt(dx_h ** 2 + dy_h ** 2 + nz ** 2)
    nx = dx_h / norm_len
    ny = dy_h / norm_len
    nz = nz / norm_len
    nor_rgb = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)

    atlas_rgba = np.concatenate([atlas_rgb, atlas_a[..., None]], axis=-1)
    save_exr(os.path.join(OUT_DIR, 'grass_strains_atlas.exr'), atlas_rgba)
    save_exr(os.path.join(OUT_DIR, 'grass_strains_nor.exr'), nor_rgb)


if __name__ == '__main__':
    print('=== Converting Surface PBR Textures to 16-bit Half-Float Linear OpenEXR (.exr) ===')
    convert_surface_map('road_asphalt.webp', 'road_asphalt.exr', 1536, is_albedo=True, hdr_boost=1.35)
    convert_surface_map('road_asphalt_nor.webp', 'road_asphalt_nor.exr', 512, is_albedo=False)
    convert_surface_map('road_asphalt_rough.webp', 'road_asphalt_rough.exr', 512, is_albedo=False)

    convert_surface_map('terrain_grass.webp', 'terrain_grass.exr', 1024, is_albedo=True, hdr_boost=1.20)
    convert_surface_map('terrain_grass_nor.webp', 'terrain_grass_nor.exr', 512, is_albedo=False)

    convert_surface_map('forest_floor_diff.webp', 'forest_floor_diff.exr', 1024, is_albedo=True, hdr_boost=1.18)
    convert_surface_map('forest_floor_nor.webp', 'forest_floor_nor.exr', 512, is_albedo=False)
    convert_surface_map('forest_floor_rough.webp', 'forest_floor_rough.exr', 512, is_albedo=False)

    convert_surface_map('cliff_diff.webp', 'cliff_diff.exr', 1024, is_albedo=True, hdr_boost=1.30)
    convert_surface_map('cliff_nor.webp', 'cliff_nor.exr', 512, is_albedo=False)
    convert_surface_map('cliff_rough.webp', 'cliff_rough.exr', 512, is_albedo=False)

    build_grass_strains_atlas(1024)
    total_mb = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR)) / (1024 * 1024)
    print(f'\nDone! Total HDR EXR texture footprint: {total_mb:.2f} MB')
