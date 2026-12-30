#!/usr/bin/env python3
"""
Post-processes bespoke image-generator textures under public/assets/nurburgring_tex/
into power-of-two seamlessly tiled albedo, tangent-space normal, roughness, and
alpha-cutout PNG maps.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import sobel, gaussian_filter

TEX_DIR = Path(__file__).resolve().parent.parent / "public" / "assets" / "nurburgring_tex"
TEX_DIR.mkdir(parents=True, exist_ok=True)


def make_seamless_mirror_blend(arr: np.ndarray, border: int = 96) -> np.ndarray:
    h, w, _ = arr.shape
    out = arr.astype(np.float32).copy()
    t = np.linspace(0, np.pi, border, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(t)

    rolled_x = np.roll(out, w // 2, axis=1)
    wx = np.ones((1, w, 1), dtype=np.float32)
    wx[0, :border, 0] = ramp
    wx[0, -border:, 0] = ramp[::-1]
    out = out * wx + rolled_x * (1.0 - wx)

    rolled_y = np.roll(out, h // 2, axis=0)
    wy = np.ones((h, 1, 1), dtype=np.float32)
    wy[:border, 0, 0] = ramp
    wy[-border:, 0, 0] = ramp[::-1]
    out = out * wy + rolled_y * (1.0 - wy)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_seamless_horizontal(arr: np.ndarray, border: int = 96) -> np.ndarray:
    h, w, _ = arr.shape
    out = arr.astype(np.float32).copy()
    rolled = np.roll(out, w // 2, axis=1)
    t = np.linspace(0, np.pi, border, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(t)
    wx = np.ones((1, w, 1), dtype=np.float32)
    wx[0, :border, 0] = ramp
    wx[0, -border:, 0] = ramp[::-1]
    return np.clip(out * wx + rolled * (1.0 - wx), 0, 255).astype(np.uint8)


def make_seamless_vertical(arr: np.ndarray, border: int = 72) -> np.ndarray:
    h, w, _ = arr.shape
    out = arr.astype(np.float32).copy()
    rolled = np.roll(out, h // 2, axis=0)
    t = np.linspace(0, np.pi, border, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(t)
    wy = np.ones((h, 1, 1), dtype=np.float32)
    wy[:border, 0, 0] = ramp
    wy[-border:, 0, 0] = ramp[::-1]
    return np.clip(out * wy + rolled * (1.0 - wy), 0, 255).astype(np.uint8)


def bake_normal_from_albedo(arr: np.ndarray, strength: float = 2.6) -> Image.Image:
    gray = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]) / 255.0
    gray = gaussian_filter(gray, sigma=0.7)
    dx = sobel(gray, axis=1, mode="wrap") * strength
    dy = sobel(gray, axis=0, mode="wrap") * strength
    nz = np.ones_like(gray)
    length = np.sqrt(dx * dx + dy * dy + nz * nz) + 1e-6
    rgb = np.stack([(-dx / length) * 0.5 + 0.5, (dy / length) * 0.5 + 0.5, (nz / length) * 0.5 + 0.5], axis=-1)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def bake_roughness_from_albedo(arr: np.ndarray, lo: float, hi: float, invert: bool = True) -> Image.Image:
    gray = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]) / 255.0
    g_min, g_max = np.percentile(gray, 2), np.percentile(gray, 98)
    norm = np.clip((gray - g_min) / max(1e-4, g_max - g_min), 0.0, 1.0)
    if invert:
        norm = 1.0 - norm
    r = lo + norm * (hi - lo)
    u8 = np.clip(r * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")


def process_pbr(name: str, strength: float, r_lo: float, r_hi: float, wrap: str = "both"):
    src = TEX_DIR / f"{name}.png"
    if not src.exists():
        print(f"[skip] Missing {src.name}")
        return
    im = Image.open(src).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.array(im)
    if wrap == "both":
        arr = make_seamless_mirror_blend(arr, border=96)
    elif wrap == "h":
        arr = make_seamless_horizontal(arr, border=72)
    elif wrap == "v":
        arr = make_seamless_vertical(arr, border=72)
    Image.fromarray(arr, mode="RGB").save(TEX_DIR / f"{name}_tile.png", optimize=True)
    bake_normal_from_albedo(arr, strength=strength).save(TEX_DIR / f"{name}_nor.png", optimize=True)
    bake_roughness_from_albedo(arr, r_lo, r_hi).save(TEX_DIR / f"{name}_rough.png", optimize=True)
    print(f"[ok] Baked {name}_tile.png, _nor.png, _rough.png")


def process_fence_alpha():
    """Convert dark galvanized diamond mesh on solid white bg into crisp RGBA cutout."""
    src = TEX_DIR / "nring_fia_fence.png"
    if not src.exists():
        print("[skip] Missing nring_fia_fence.png")
        return
    im = Image.open(src).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32)
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    # Pure white background -> alpha 0; dark gunmetal wire -> alpha 255
    alpha = np.clip((232.0 - luma) / 70.0, 0.0, 1.0)
    alpha_u8 = (alpha * 255.0).astype(np.uint8)
    # Dark weathered galvanized steel wire color
    rgb = np.zeros((1024, 1024, 3), dtype=np.uint8)
    rgb[:, :, 0] = np.clip(92 + (1.0 - alpha) * 40, 0, 255).astype(np.uint8)
    rgb[:, :, 1] = np.clip(98 + (1.0 - alpha) * 40, 0, 255).astype(np.uint8)
    rgb[:, :, 2] = np.clip(104 + (1.0 - alpha) * 40, 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb, alpha_u8])
    Image.fromarray(rgba, mode="RGBA").save(TEX_DIR / "nring_fia_fence_alpha.png", optimize=True)
    print(f"[ok] Baked nring_fia_fence_alpha.png (wire coverage {np.mean(alpha > 0.3)*100:.1f}%)")


def process_graffiti_alpha():
    """Convert chalk/paint markings on pure black bg into subtle weathered RGBA decal."""
    src = TEX_DIR / "nring_track_graffiti.png"
    if not src.exists():
        print("[skip] Missing nring_track_graffiti.png")
        return
    im = Image.open(src).convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.float32)
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    alpha = np.clip((luma - 28.0) / 140.0, 0.0, 1.0) * 0.85
    # Slight softening so chalk blends naturally into asphalt grit
    alpha = gaussian_filter(alpha, sigma=0.4)
    rgba = np.dstack([np.clip(arr * 1.15, 0, 255).astype(np.uint8), (alpha * 255.0).astype(np.uint8)])
    Image.fromarray(rgba, mode="RGBA").save(TEX_DIR / "nring_track_graffiti_alpha.png", optimize=True)
    print(f"[ok] Baked nring_track_graffiti_alpha.png (paint coverage {np.mean(alpha > 0.1)*100:.1f}%)")


def main():
    process_pbr("nring_kerb_redwhite", strength=2.2, r_lo=0.58, r_hi=0.88, wrap="v")
    process_pbr("nring_armco_galvanized", strength=2.8, r_lo=0.28, r_hi=0.56, wrap="h")
    process_pbr("nring_karussell_concrete", strength=2.6, r_lo=0.68, r_hi=0.94, wrap="both")
    process_pbr("eifel_house_facade", strength=2.2, r_lo=0.72, r_hi=0.94, wrap="h")
    process_pbr("eifel_slate_roof", strength=2.5, r_lo=0.55, r_hi=0.82, wrap="both")
    process_pbr("burg_basalt_masonry", strength=3.0, r_lo=0.74, r_hi=0.96, wrap="both")
    process_pbr("eifel_wild_meadow", strength=2.6, r_lo=0.78, r_hi=0.96, wrap="both")
    process_fence_alpha()
    process_graffiti_alpha()


if __name__ == "__main__":
    main()
