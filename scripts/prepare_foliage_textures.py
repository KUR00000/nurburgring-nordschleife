"""Convert white-background botanical macro photos into ULTRA-CLEAN, RICH DARK-EMERALD
RGBA cutout sheets + matching OpenGL normal maps with ZERO white fringes.
"""

import glob
import os
import numpy as np
from PIL import Image

ROOT = '/home/kuro/higt'
RAW_DIR = os.path.join(ROOT, '.cache/foliage_raw')
OUT_DIR = os.path.join(ROOT, '.cache/foliage_rgba')
os.makedirs(OUT_DIR, exist_ok=True)


def find_raw(stem: str) -> str:
    matches = sorted(glob.glob(os.path.join(RAW_DIR, f'{stem}*')))
    if not matches:
        raise FileNotFoundError(f'Missing raw botanical image matching {stem}* in {RAW_DIR}')
    return matches[0]


def erode_mask(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    out = mask.copy()
    for _ in range(iterations):
        up = np.roll(out, 1, axis=0); up[0, :] = False
        dn = np.roll(out, -1, axis=0); dn[-1, :] = False
        lt = np.roll(out, 1, axis=1); lt[:, 0] = False
        rt = np.roll(out, -1, axis=1); rt[:, -1] = False
        out = out & up & dn & lt & rt
    return out


def dilate_rgb(rgb: np.ndarray, seed_mask: np.ndarray, iterations: int = 28) -> np.ndarray:
    out = np.where(seed_mask[..., None], rgb, 0.0).astype(np.float32)
    valid = seed_mask.copy()
    h, w = valid.shape
    for _ in range(iterations):
        if valid.all():
            break
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sc = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            if dy == 1: sv[0, :] = False
            elif dy == -1: sv[-1, :] = False
            if dx == 1: sv[:, 0] = False
            elif dx == -1: sv[:, -1] = False
            acc += sc * sv[..., None]
            cnt += sv
        fill = (~valid) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    if (~valid).any() and seed_mask.any():
        out[~valid] = rgb[seed_mask].mean(axis=0)
    return out


def build_normal_map(rgb: np.ndarray, mask: np.ndarray, strength: float = 2.6) -> np.ndarray:
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gx = np.roll(lum, -1, axis=1) - np.roll(lum, 1, axis=1)
    gy = np.roll(lum, -1, axis=0) - np.roll(lum, 1, axis=0)
    nx = -gx * strength * mask
    ny = gy * strength * mask
    nz = np.ones_like(lum)
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    nor = np.stack([(nx / length) * 0.5 + 0.5, (ny / length) * 0.5 + 0.5, (nz / length) * 0.5 + 0.5], axis=-1)
    return np.clip(nor * 255.0, 0, 255).astype(np.uint8)


def process_sheet(stem: str, out_base: str, size: int, erode_px: int, lum_cut: float, contrast: float, mult: tuple[float, float, float]) -> None:
    src = find_raw(stem)
    img = Image.open(src).convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
    rgb = np.asarray(img, dtype=np.float32) / 255.0

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = rgb.max(axis=-1)
    cmin = rgb.min(axis=-1)
    sat = np.divide(cmax - cmin, cmax, out=np.zeros_like(cmax), where=cmax > 1e-4)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    is_leaf_green = (g > b + 0.03) & (sat > 0.14) & (lum < 0.86)
    is_wood_bark = (r > b + 0.035) & (sat > 0.12) & (lum < 0.68)
    is_dark_detail = (lum < lum_cut) & (sat > 0.08)

    fg_mask = is_leaf_green | is_wood_bark | is_dark_detail
    core_mask = erode_mask(fg_mask, iterations=erode_px)

    # Rich deep conifer/oak chroma & micro-contrast (eliminates washed-out pale sage needles!)
    rgb_clean = np.clip((rgb ** contrast) * np.array(mult, dtype=np.float32), 0.0, 1.0)
    rgb_dilated = dilate_rgb(rgb_clean, core_mask, iterations=28)
    alpha_u8 = core_mask.astype(np.uint8) * 255

    rgba = np.concatenate([np.clip(rgb_dilated * 255.0, 0, 255).astype(np.uint8), alpha_u8[..., None]], axis=-1)
    Image.fromarray(rgba, 'RGBA').save(os.path.join(OUT_DIR, f'{out_base}_rgba.png'), 'PNG', optimize=True)

    nor = build_normal_map(rgb_dilated, core_mask, strength=2.5)
    Image.fromarray(nor, 'RGB').save(os.path.join(OUT_DIR, f'{out_base}_nor.png'), 'PNG', optimize=True)

    fg_lum = (0.299 * rgb_dilated[..., 0] + 0.587 * rgb_dilated[..., 1] + 0.114 * rgb_dilated[..., 2])[core_mask]
    print(f'[ok] {out_base}: cov={core_mask.mean()*100:.1f}%, mean_lum={fg_lum.mean():.2f}')


if __name__ == '__main__':
    # Rich natural Alpine Norway spruce olive-emerald (bright sunlit tips + deep shadow needles, NO black crush!)
    process_sheet('spruce_bough', 'spruce_bough', 1024, erode_px=1, lum_cut=0.58, contrast=1.08, mult=(0.94, 1.04, 0.74))
    # Lush sunlit European oak canopy
    process_sheet('oak_bough', 'oak_bough', 1024, erode_px=1, lum_cut=0.62, contrast=1.06, mult=(0.96, 1.05, 0.78))
    # Grass tuft fallback
    process_sheet('grass_tuft', 'grass_tuft', 512, erode_px=1, lum_cut=0.62, contrast=1.06, mult=(0.98, 1.06, 0.76))
