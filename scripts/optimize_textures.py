"""Generate crisp 2K road & grass diffuse WebPs PLUS real tangent-space OpenGL normal maps
and worn tire-track roughness maps directly from the user's 2048x2048 Nano Banana textures.
"""

import glob
import os
import numpy as np
from PIL import Image, ImageFilter

ROOT = '/home/kuro/higt'
OUT_DIR = os.path.join(ROOT, 'public/assets/textures')
os.makedirs(OUT_DIR, exist_ok=True)


def find_one(pattern: str) -> str:
    matches = sorted(glob.glob(os.path.join(ROOT, pattern)))
    if not matches:
        raise FileNotFoundError(f'No file matching {pattern}')
    return matches[0]


def clean_corner_sparkle(img: Image.Image) -> Image.Image:
    """Softly replace the Gemini sparkle mark in lower-right corner with matching nearby patch."""
    w, h = img.size
    px_box = (int(w * 0.78), int(h * 0.78), int(w * 0.90), int(h * 0.90))
    patch = img.crop((int(w * 0.78), int(h * 0.62), int(w * 0.90), int(h * 0.74)))
    mask = Image.new('L', patch.size, 0)
    mp = mask.load()
    pw, ph = patch.size
    for y in range(ph):
        for x in range(pw):
            dx = abs(x - pw / 2) / (pw / 2)
            dy = abs(y - ph / 2) / (ph / 2)
            d = max(dx, dy)
            val = 1.0 if d < 0.65 else max(0.0, (1.0 - d) / 0.35)
            mp[x, y] = int(val * 255)
    img.paste(patch, px_box, mask)
    return img


def luminance_to_normal_webp(img: Image.Image, dst_name: str, size: int, strength: float, quality: int = 90) -> None:
    """Create a high-frequency OpenGL (+Y up) tangent-space normal map from texture luminance."""
    small = img.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    # Blend fine 1px derivative with slight 2px derivative so micro-pebbles AND tar cracks read cleanly
    gx1 = np.roll(lum, -1, axis=1) - np.roll(lum, 1, axis=1)
    gy1 = np.roll(lum, -1, axis=0) - np.roll(lum, 1, axis=0)
    gx2 = (np.roll(lum, -2, axis=1) - np.roll(lum, 2, axis=1)) * 0.5
    gy2 = (np.roll(lum, -2, axis=0) - np.roll(lum, 2, axis=0)) * 0.5

    gx = gx1 * 0.72 + gx2 * 0.28
    gy = gy1 * 0.72 + gy2 * 0.28
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(lum)
    inv_len = 1.0 / (np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8)
    nor = np.stack([(nx * inv_len) * 0.5 + 0.5, (ny * inv_len) * 0.5 + 0.5, (nz * inv_len) * 0.5 + 0.5], axis=-1)
    nor_u8 = np.clip(nor * 255.0, 0, 255).astype(np.uint8)
    dst = os.path.join(OUT_DIR, dst_name)
    Image.fromarray(nor_u8, 'RGB').save(dst, 'WEBP', quality=quality, method=6)
    print(f'  [normal] {dst_name} ({size}x{size}, {os.path.getsize(dst)/1024:.1f} KB)')


def build_road_roughness(img: Image.Image, dst_name: str, size: int = 1024) -> None:
    """Create asphalt roughness map: smoother glossy worn wheel tracks (~0.64),
    rough matte gravel shoulders & cracks (~0.94), matte painted white center line (~0.84)."""
    small = img.resize((size, size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    # Base micro-roughness from aggregate luminance (dark pores rougher, polished grains slightly smoother)
    rough = 0.72 + (0.55 - lum) * 0.42
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]

    # Worn wheel track bands in left & right lanes
    track_l = np.exp(-((u - 0.27) / 0.085) ** 2) + np.exp(-((u - 0.39) / 0.065) ** 2) * 0.5
    track_r = np.exp(-((u - 0.73) / 0.085) ** 2) + np.exp(-((u - 0.61) / 0.065) ** 2) * 0.5
    tracks = np.clip(track_l + track_r, 0.0, 1.0)
    rough -= tracks * 0.16

    # Rough coarse gravel curbs along outer 11% edges
    edge_mask = np.clip((np.abs(u - 0.5) - 0.39) / 0.08, 0.0, 1.0)
    rough = rough * (1.0 - edge_mask) + 0.96 * edge_mask

    # Dashed white center line paint stays moderately matte
    line_mask = (np.abs(u - 0.5) < 0.03) & (lum > 0.65)
    rough = np.where(line_mask, 0.82, rough)

    rough = np.clip(rough, 0.56, 0.98)
    u8 = (rough * 255.0).astype(np.uint8)
    dst = os.path.join(OUT_DIR, dst_name)
    Image.fromarray(u8, 'L').save(dst, 'WEBP', quality=84, method=6)
    print(f'  [rough]  {dst_name} ({size}x{size}, {os.path.getsize(dst)/1024:.1f} KB)')


if __name__ == '__main__':
    print('=== Road Asphalt (2K Diffuse + 2K Normal + 1K Roughness) ===')
    road = clean_corner_sparkle(Image.open(find_one('Weathered_asphalt_road_texture_*.png')).convert('RGB'))
    # Subtle micro-contrast sharpening so road pebbles pop under crisp sunlight
    road_sharp = road.filter(ImageFilter.UnsharpMask(radius=1.1, percent=65, threshold=2))
    road_dst = os.path.join(OUT_DIR, 'road_asphalt.webp')
    road_sharp.save(road_dst, 'WEBP', quality=90, method=6)
    print(f'  [diff]   road_asphalt.webp ({road.size[0]}x{road.size[1]}, {os.path.getsize(road_dst)/1024:.1f} KB)')
    luminance_to_normal_webp(road_sharp, 'road_asphalt_nor.webp', 1536, strength=5.8, quality=90)
    build_road_roughness(road_sharp, 'road_asphalt_rough.webp', 1024)

    print('\n=== Alpine Hillside Grass (2K Diffuse + 1K Normal) ===')
    grass = clean_corner_sparkle(Image.open(find_one('Alpine_hillside_grass_texture_*.png')).convert('RGB'))
    grass_sharp = grass.filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=2))
    grass_dst = os.path.join(OUT_DIR, 'terrain_grass.webp')
    grass_sharp.save(grass_dst, 'WEBP', quality=86, method=6)
    print(f'  [diff]   terrain_grass.webp ({grass.size[0]}x{grass.size[1]}, {os.path.getsize(grass_dst)/1024:.1f} KB)')
    luminance_to_normal_webp(grass_sharp, 'terrain_grass_nor.webp', 1024, strength=3.6, quality=88)
