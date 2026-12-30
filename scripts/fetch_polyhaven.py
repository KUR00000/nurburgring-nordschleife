"""Download real CC0 Poly Haven assets for the Target-Calibrated Photorealism Upgrade:
- 2K clouded alpine daylight HDRI: kloofendal_48d_partly_cloudy_puresky -> alps_cloudy_2k.hdr
- 2K golden-hour HDRI:             kloppenheim_06_puresky             -> alps_golden_2k.hdr
- Forest floor PBR (pine needles): forest_ground_04 -> forest_floor_{diff,nor,rough}.webp
- Real 3D bent-blade grass clumps: grass_medium_01 (1k gltf) -> .cache/polyhaven/grass_medium_01/
(Skips already-downloaded cached files.)
"""

import json
import os
import urllib.request
from PIL import Image

ROOT = '/home/kuro/higt'
CACHE = os.path.join(ROOT, '.cache/polyhaven')
HDRI_DIR = os.path.join(ROOT, 'public/assets/hdri')
TEX_DIR = os.path.join(ROOT, 'public/assets/textures')

os.makedirs(CACHE, exist_ok=True)
os.makedirs(HDRI_DIR, exist_ok=True)
os.makedirs(TEX_DIR, exist_ok=True)

HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; InfiniteMountainRoad/2.0)'}


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode())


def download(url: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        print(f'  [cached] {os.path.relpath(dst, ROOT)} ({os.path.getsize(dst)/1024:.0f} KB)')
        return
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=90) as r, open(dst, 'wb') as f:
        while True:
            chunk = r.read(65536)
            if not chunk:
                break
            f.write(chunk)
    print(f'  [ok] {os.path.relpath(dst, ROOT)} ({os.path.getsize(dst)/1024:.0f} KB)')


def to_webp(src: str, dst: str, size: int = 1024, quality: int = 86) -> None:
    img = Image.open(src).convert('RGB')
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    img.save(dst, 'WEBP', quality=quality, method=6)
    print(f'  [webp] {os.path.relpath(dst, ROOT)} ({size}x{size}, {os.path.getsize(dst)/1024:.1f} KB)')


def fetch_hdri(asset_id: str, out_name: str) -> None:
    print(f'\n=== HDRI: {asset_id} (2k) ===')
    files = get_json(f'https://api.polyhaven.com/files/{asset_id}')
    url = files['hdri']['2k']['hdr']['url']
    download(url, os.path.join(HDRI_DIR, out_name))


def fetch_pbr_tex(asset_id: str, out_prefix: str, size: int = 1024) -> None:
    print(f'\n=== PBR Texture: {asset_id} (1k -> {out_prefix}_*.webp) ===')
    files = get_json(f'https://api.polyhaven.com/files/{asset_id}')
    tmp = os.path.join(CACHE, asset_id)
    diff_src = os.path.join(tmp, 'diff.jpg')
    nor_src = os.path.join(tmp, 'nor_gl.jpg')
    rough_src = os.path.join(tmp, 'rough.jpg')
    download(files['Diffuse']['1k']['jpg']['url'], diff_src)
    download(files['nor_gl']['1k']['jpg']['url'], nor_src)
    download(files['Rough']['1k']['jpg']['url'], rough_src)
    to_webp(diff_src, os.path.join(TEX_DIR, f'{out_prefix}_diff.webp'), size, 86)
    to_webp(nor_src, os.path.join(TEX_DIR, f'{out_prefix}_nor.webp'), size, 92)
    to_webp(rough_src, os.path.join(TEX_DIR, f'{out_prefix}_rough.webp'), size, 84)


def fetch_gltf_model(asset_id: str) -> None:
    print(f'\n=== Model: {asset_id} (1k gltf) ===')
    files = get_json(f'https://api.polyhaven.com/files/{asset_id}')
    entry = files['gltf']['1k']['gltf']
    model_dir = os.path.join(CACHE, asset_id)
    gltf_dst = os.path.join(model_dir, f'{asset_id}_1k.gltf')
    download(entry['url'], gltf_dst)
    for rel_path, info in entry.get('include', {}).items():
        download(info['url'], os.path.join(model_dir, rel_path))


if __name__ == '__main__':
    fetch_hdri('kloofendal_48d_partly_cloudy_puresky', 'alps_cloudy_2k.hdr')
    fetch_hdri('kloppenheim_06_puresky', 'alps_golden_2k.hdr')
    fetch_pbr_tex('forest_ground_04', 'forest_floor', 1024)
    fetch_gltf_model('grass_medium_01')
    fetch_gltf_model('dry_branches_medium_01')
    fetch_gltf_model('bark_debris_01')
    fetch_gltf_model('tree_stump_01')
    print('\nAll new target-quality Poly Haven assets fetched cleanly.')
