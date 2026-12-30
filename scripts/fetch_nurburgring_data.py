#!/usr/bin/env python3
"""
Fetches and bakes real-world geographic, elevation, forest, GP-Strecke, castle,
and village data for the Nürburgring Nordschleife (20.832 km) from:
  - OpenStreetMap Overpass API (Relation 38566 Nordschleife, Relation 38567 GP-Strecke,
    Burg Nürburg way 31010481, villages/buildings, forests/woods)
  - OpenTopoData EU-DEM 25m (track elevation profile + 2D Eifel terrain DEM)

Caches all raw API responses under .cache/nurburgring/ so re-runs are instant.
Outputs compact static assets under public/assets/track/:
  - track_samples.bin   (Float32Array, 16 floats per 4.0m sample)
  - track_meta.json     (sections, bridges, kmMarkers, demConfig, totalLength)
  - eifel_dem.bin       (Float32Array, 256x256 terrain height grid relative to 320m)
  - forest_mask.bin     (Uint8Array, 256x256 forest density mask)
  - nurburgring_world.json (Burg Nürburg polygon, buildings, GP-Strecke, grandstands)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, gaussian_filter, zoom

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache" / "nurburgring"
OUT_DIR = ROOT / "public" / "assets" / "track"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Projection center (near center of Nordschleife loop)
LAT0 = 50.3555
LON0 = 6.9685
M_LAT = 111320.0
M_LON = 111320.0 * math.cos(math.radians(LAT0))
BASE_ELE = 320.0  # Breidscheid ~320m ASL -> near y=0 in Three.js

# DEM grid bounds (7.6 km x 7.6 km centered on (0,0))
DEM_HALF_SIZE = 3800.0
DEM_SIZE = DEM_HALF_SIZE * 2.0
DEM_ORIGIN_X = -DEM_HALF_SIZE
DEM_ORIGIN_Z = -DEM_HALF_SIZE
DEM_QUERY_RES = 48
DEM_OUT_RES = 256
SAMPLE_SPACING = 4.0

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

HEADERS = {
    "User-Agent": "Nurburgring3DBuilder/1.0 (https://github.com/nurburgring-threejs)",
    "Accept": "application/json",
}

# Section classification overrides (clockwise Nordschleife)
KARUSSELL_WAY_ID = 414785755
MINI_KARUSSELL_WAY_ID = 799394523
T13_WAY_ID = 41395670

KERB_SECTIONS = {
    "hatzenbach", "hatzenbogen", "hocheichen", "adenauer forst", "wehrseifen",
    "breidscheid", "exmühle", "bergwerk", "wippermann", "eschbach", "brünnchen",
    "pflanzgarten", "sprunghügel", "stefan-bellof-s", "schwalbenschwanz",
    "hohenrain", "tiergarten", "sabine-schmitz-kurve", "kallenhard", "metzgesfeld",
}
CATCH_FENCE_SECTIONS = {
    "t13", "sabine-schmitz-kurve", "flugplatz", "schwedenkreuz", "aremberg",
    "adenauer forst", "breidscheid", "exmühle", "bergwerk", "karussell",
    "brünnchen", "eiskurve", "pflanzgarten", "sprunghügel", "mini-karussell",
    "döttinger höhe", "antoniusbuche", "tiergarten", "hohenrain",
}
GRAFFITI_SECTIONS = {
    "breidscheid", "brünnchen", "karussell", "adenauer forst", "exmühle",
    "bergwerk", "wehrseifen", "hatzenbach", "pflanzgarten", "hohe acht",
}


def latlon_to_xz(lat: float, lon: float) -> tuple[float, float]:
    """Project WGS84 lat/lon to local Three.js metric coords (+X East, -Z North)."""
    x = (lon - LON0) * M_LON
    z = -(lat - LAT0) * M_LAT
    return x, z


def xz_to_latlon(x: float, z: float) -> tuple[float, float]:
    lat = LAT0 - z / M_LAT
    lon = LON0 + x / M_LON
    return lat, lon


def cache_path(name: str) -> Path:
    return CACHE_DIR / name


def overpass_query(name: str, query: str) -> dict:
    cp = cache_path(f"osm_{name}.json")
    if cp.exists() and cp.stat().st_size > 100:
        print(f"[cache] Loaded {cp.name}")
        return json.loads(cp.read_text(encoding="utf-8"))

    data_bytes = urllib.parse.urlencode({"data": query}).encode("utf-8")
    last_err = None
    for endpoint in OVERPASS_ENDPOINTS:
        for attempt in range(3):
            try:
                print(f"[overpass] Fetching {name} from {endpoint} (attempt {attempt + 1})...")
                req = urllib.request.Request(endpoint, data=data_bytes, headers=HEADERS, method="POST")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if "elements" not in parsed:
                    raise RuntimeError(f"Unexpected Overpass payload: {raw[:200]}")
                cp.write_text(raw, encoding="utf-8")
                print(f"[overpass] Saved {cp.name} ({len(parsed['elements'])} elements)")
                return parsed
            except Exception as exc:
                last_err = exc
                print(f"[overpass] WARN: {exc}")
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed Overpass query '{name}': {last_err}")


def fetch_elevation_batches(tag: str, coords_latlon: list[tuple[float, float]]) -> list[float]:
    """Fetch EU-DEM 25m elevations in batches of 100 with rate limiting and disk caching."""
    batch_size = 100
    out: list[float] = []
    n_batches = math.ceil(len(coords_latlon) / batch_size)

    for b in range(n_batches):
        chunk = coords_latlon[b * batch_size : (b + 1) * batch_size]
        key_str = f"{tag}_{b}_{len(chunk)}_{chunk[0][0]:.5f}_{chunk[-1][1]:.5f}"
        h = hashlib.md5(key_str.encode()).hexdigest()[:10]
        cp = cache_path(f"ele_{tag}_{b:03d}_{h}.json")

        if cp.exists() and cp.stat().st_size > 20:
            payload = json.loads(cp.read_text(encoding="utf-8"))
        else:
            locs = "|".join(f"{lat:.6f},{lon:.6f}" for lat, lon in chunk)
            url = f"https://api.opentopodata.org/v1/eudem25m?locations={locs}"
            payload = None
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers=HEADERS)
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        raw = resp.read().decode("utf-8")
                    payload = json.loads(raw)
                    if payload.get("status") != "OK":
                        raise RuntimeError(f"Bad elevation status: {payload.get('status')}")
                    cp.write_text(raw, encoding="utf-8")
                    break
                except urllib.error.HTTPError as exc:
                    print(f"[eudem] HTTP {exc.code} batch {b + 1}/{n_batches} attempt {attempt + 1}")
                    time.sleep(2.0 * (attempt + 1))
                except Exception as exc:
                    print(f"[eudem] WARN batch {b + 1}/{n_batches}: {exc}")
                    time.sleep(2.0 * (attempt + 1))
            if payload is None:
                raise RuntimeError(f"Failed EU-DEM batch {b + 1}/{n_batches} for {tag}")
            if b % 5 == 0 or b == n_batches - 1:
                print(f"[eudem] {tag}: batch {b + 1}/{n_batches} OK")
            if b < n_batches - 1:
                time.sleep(1.18)

        for res in payload["results"]:
            ele = res.get("elevation")
            if ele is None or not math.isfinite(float(ele)):
                out.append(out[-1] if out else 500.0)
            else:
                out.append(float(ele))

    assert len(out) == len(coords_latlon), f"Elevation count mismatch: {len(out)} vs {len(coords_latlon)}"
    return out


def chain_nordschleife_ways(osm_rel_data: dict) -> tuple[list[tuple[float, float]], list[dict]]:
    """
    Chain all 53 ways of Relation 38566 head-to-tail into a single closed clockwise loop,
    rotated to start at T13 (way 41395670).
    Returns:
      - ring_xz: list of (x, z) points (not duplicating the final closure vertex)
      - way_spans: list of dicts with metadata per chained way in arc-order
    """
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in osm_rel_data["elements"] if e["type"] == "node"}
    ways = {e["id"]: e for e in osm_rel_data["elements"] if e["type"] == "way"}
    rel = [e for e in osm_rel_data["elements"] if e["type"] == "relation"][0]

    member_way_ids = [m["ref"] for m in rel["members"] if m["type"] == "way" and m["ref"] in ways]
    remaining = list(dict.fromkeys(member_way_ids))  # preserve order, deduplicate

    # Build start/end adjacency
    # Start chaining from T13 way
    start_id = T13_WAY_ID if T13_WAY_ID in remaining else remaining[0]
    remaining.remove(start_id)

    def way_pts(wid: int, rev: bool = False) -> list[int]:
        nds = list(ways[wid]["nodes"])
        if rev:
            nds.reverse()
        return nds

    def dist_nodes(a_id: int, b_id: int) -> float:
        ax, az = latlon_to_xz(*nodes[a_id])
        bx, bz = latlon_to_xz(*nodes[b_id])
        return math.hypot(bx - ax, bz - az)

    # Check initial orientation of T13: it should head toward Sabine-Schmitz-Kurve / Hatzenbach (SW/W)
    ordered_chains: list[tuple[int, list[int]]] = [(start_id, way_pts(start_id, False))]

    while remaining:
        cur_end = ordered_chains[-1][1][-1]
        best = None
        for wid in remaining:
            nds = ways[wid]["nodes"]
            if nds[0] == cur_end:
                best = (0.0, wid, False)
                break
            if nds[-1] == cur_end:
                best = (0.0, wid, True)
                break
            d0 = dist_nodes(cur_end, nds[0])
            d1 = dist_nodes(cur_end, nds[-1])
            if best is None or d0 < best[0]:
                best = (d0, wid, False)
            if d1 < best[0]:
                best = (d1, wid, True)
        assert best is not None
        gap_m, wid, rev = best
        if gap_m > 5.0:
            print(f"[warn] Way chaining gap {gap_m:.2f}m before way {wid}")
        remaining.remove(wid)
        ordered_chains.append((wid, way_pts(wid, rev)))

    # Build flat node list and verify closure
    ring_node_ids: list[int] = []
    way_spans: list[dict] = []
    cur_idx = 0

    for wid, nds in ordered_chains:
        if ring_node_ids and nds[0] == ring_node_ids[-1]:
            use_nds = nds[1:]
            idx_start = cur_idx - 1
        else:
            use_nds = nds
            idx_start = cur_idx
        ring_node_ids.extend(use_nds)
        idx_end = len(ring_node_ids) - 1
        cur_idx = len(ring_node_ids)

        tags = ways[wid].get("tags", {})
        try:
            width = float(str(tags.get("width", "8.2")).split()[0])
        except ValueError:
            width = 8.2
        way_spans.append({
            "wayId": wid,
            "name": tags.get("name", ""),
            "width": max(6.8, min(14.0, width)),
            "bridge": tags.get("bridge") == "yes",
            "surface": tags.get("surface", "asphalt"),
            "idxStart": max(0, idx_start),
            "idxEnd": idx_end,
        })

    # Drop duplicate final closing node if identical to first
    closure_gap = dist_nodes(ring_node_ids[-1], ring_node_ids[0])
    if ring_node_ids[-1] == ring_node_ids[0] or closure_gap < 0.5:
        ring_node_ids.pop()
    print(f"[chain] Chained {len(ordered_chains)} ways -> {len(ring_node_ids)} vertices, closure gap = {closure_gap:.3f} m")

    # Check clockwise orientation in (East, North) = (x, -z)
    pts_xz = [latlon_to_xz(*nodes[nid]) for nid in ring_node_ids]
    signed_area = 0.0
    n = len(pts_xz)
    for i in range(n):
        x1, z1 = pts_xz[i]
        x2, z2 = pts_xz[(i + 1) % n]
        # In (x, z) where +z is South, clockwise on map (East, North) => positive shoelace in (x, z)
        signed_area += x1 * z2 - x2 * z1
    print(f"[chain] Signed area (x,z): {signed_area:.0f} (positive => clockwise on map)")
    if signed_area < 0:
        print("[chain] Reversing loop to enforce clockwise direction!")
        pts_xz.reverse()
        n_pts = len(pts_xz)
        for ws in way_spans:
            ws["idxStart"], ws["idxEnd"] = n_pts - 1 - ws["idxEnd"], n_pts - 1 - ws["idxStart"]
        way_spans.reverse()

    # Re-rotate so T13 is still index 0 if reversed
    t13_ws = next((w for w in way_spans if w["wayId"] == T13_WAY_ID), None)
    if t13_ws and t13_ws["idxStart"] > 0:
        shift = t13_ws["idxStart"]
        n_pts = len(pts_xz)
        pts_xz = pts_xz[shift:] + pts_xz[:shift]
        for ws in way_spans:
            ws["idxStart"] = (ws["idxStart"] - shift) % n_pts
            ws["idxEnd"] = (ws["idxEnd"] - shift) % n_pts
        way_spans.sort(key=lambda w: w["idxStart"])

    return pts_xz, way_spans


def build_track_data(osm_rel: dict):
    pts_xz, way_spans = chain_nordschleife_ways(osm_rel)
    n = len(pts_xz)
    arr = np.array(pts_xz, dtype=np.float64)

    # Cumulative arc length (closed)
    diffs = np.roll(arr, -1, axis=0) - arr
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.zeros(n + 1, dtype=np.float64)
    cum_s[1:] = np.cumsum(seg_lens)
    raw_len = cum_s[-1]
    print(f"[spline] Raw polyline length: {raw_len:.1f} m")

    # Assign raw vertex indices -> way metadata
    raw_s = cum_s[:n]
    for ws in way_spans:
        ws["sStart"] = float(raw_s[ws["idxStart"] % n])
        ws["sEnd"] = float(raw_s[ws["idxEnd"] % n])
        if ws["sEnd"] < ws["sStart"]:
            ws["sEnd"] = float(raw_len)

    # Periodic cubic spline in (x, z)
    arr_closed = np.vstack([arr, arr[0]])
    cs_x = CubicSpline(cum_s, arr_closed[:, 0], bc_type="periodic")
    cs_z = CubicSpline(cum_s, arr_closed[:, 1], bc_type="periodic")

    # High-res arc-length reparameterization for uniform 4.0 m spacing
    fine_count = max(20000, int(raw_len * 2))
    u_fine = np.linspace(0.0, raw_len, fine_count + 1)
    xf = cs_x(u_fine)
    zf = cs_z(u_fine)
    ds_fine = np.hypot(np.diff(xf), np.diff(zf))
    arc_fine = np.zeros(fine_count + 1)
    arc_fine[1:] = np.cumsum(ds_fine)
    total_len = float(arc_fine[-1])

    sample_count = int(round(total_len / SAMPLE_SPACING))
    spacing = total_len / sample_count
    s_uni = np.linspace(0.0, total_len, sample_count, endpoint=False)

    u_uni = np.interp(s_uni, arc_fine, u_fine)
    x_uni = cs_x(u_uni)
    z_uni = cs_z(u_uni)
    print(f"[spline] Uniform resampled length: {total_len:.2f} m ({sample_count} samples @ {spacing:.4f} m)")

    # Query real EU-DEM 25m elevations every ~32 m along centerline
    ele_step = max(1, int(round(32.0 / spacing)))
    ele_indices = np.arange(0, sample_count, ele_step)
    ele_latlon = [xz_to_latlon(float(x_uni[i]), float(z_uni[i])) for i in ele_indices]
    print(f"[eudem] Querying {len(ele_latlon)} track elevation points...")
    raw_eles = np.array(fetch_elevation_batches("track", ele_latlon), dtype=np.float64)

    # Smooth gently to remove 25m DEM quantization while preserving true crests/dips
    smooth_eles = gaussian_filter1d(raw_eles, sigma=1.8, mode="wrap")
    ele_s = np.append(s_uni[ele_indices], total_len)
    ele_v = np.append(smooth_eles, smooth_eles[0])
    cs_ele = CubicSpline(ele_s, ele_v, bc_type="periodic")
    ele_uni = cs_ele(s_uni)
    ele_uni = gaussian_filter1d(ele_uni, sigma=2.2, mode="wrap")
    y_uni = ele_uni - BASE_ELE

    print(
        f"[eudem] Track elevation: min={ele_uni.min():.1f}m ASL, max={ele_uni.max():.1f}m ASL, "
        f"delta={ele_uni.max() - ele_uni.min():.1f}m"
    )

    # Exact tangent, right, curvature, slope via periodic central differences
    dx = (np.roll(x_uni, -1) - np.roll(x_uni, 1)) / (2.0 * spacing)
    dy = (np.roll(y_uni, -1) - np.roll(y_uni, 1)) / (2.0 * spacing)
    dz = (np.roll(z_uni, -1) - np.roll(z_uni, 1)) / (2.0 * spacing)
    t_len = np.sqrt(dx * dx + dy * dy + dz * dz)
    tx, ty, tz = dx / t_len, dy / t_len, dz / t_len

    h_len = np.hypot(dx, dz)
    # Right-hand vector perpendicular to forward tangent on XZ plane: ( -tz, 0, +tx )
    rx = -dz / h_len
    rz = dx / h_len

    # Signed horizontal curvature: positive = turning RIGHT, negative = turning LEFT
    dtx = (np.roll(tx, -2) - np.roll(tx, 2)) / (4.0 * spacing)
    dtz = (np.roll(tz, -2) - np.roll(tz, 2)) / (4.0 * spacing)
    curvature = dtx * rx + dtz * rz

    max_grade_pct = float(np.max(np.abs(dy)) * 100.0)
    print(f"[track] Max slope grade: {max_grade_pct:.1f}% | Curvature range: [{curvature.min():.4f}, {curvature.max():.4f}]")

    # Map per-way metadata (width, bridge, karussell, section name) onto uniform samples
    half_width = np.full(sample_count, 4.2, dtype=np.float64)
    karussell = np.zeros(sample_count, dtype=np.float64)
    bridge = np.zeros(sample_count, dtype=np.float64)
    kerb_l = np.zeros(sample_count, dtype=np.float64)
    kerb_r = np.zeros(sample_count, dtype=np.float64)
    fence_l = np.zeros(sample_count, dtype=np.float64)
    fence_r = np.zeros(sample_count, dtype=np.float64)
    graffiti = np.zeros(sample_count, dtype=np.float64)
    section_idx_arr = np.zeros(sample_count, dtype=np.int32)

    # Convert raw way s-ranges proportionally to arc-length s_uni
    scale_s = total_len / raw_len
    sections_meta: list[dict] = []
    bridges_meta: list[dict] = []

    for ws in way_spans:
        s0 = ws["sStart"] * scale_s
        s1 = ws["sEnd"] * scale_s
        i0 = int(round(s0 / spacing)) % sample_count
        i1 = int(round(s1 / spacing))
        if i1 < i0:
            i1 += sample_count
        w_half = ws["width"] * 0.5
        nm = ws["name"].strip()
        nm_low = nm.lower()

        # Register named section
        if nm:
            sec_i = len(sections_meta)
            mid_s = (s0 + s1) * 0.5 % total_len
            mid_idx = int(round(mid_s / spacing)) % sample_count
            sections_meta.append({
                "name": nm,
                "sStart": round(s0, 1),
                "sEnd": round(s1 % total_len, 1),
                "sMid": round(mid_s, 1),
                "kmMark": round(mid_s / 1000.0, 2),
                "elevationM": round(float(ele_uni[mid_idx]), 1),
                "widthM": round(ws["width"], 1),
            })
        else:
            sec_i = max(0, len(sections_meta) - 1)

        if ws["bridge"]:
            mid_s = (s0 + s1) * 0.5 % total_len
            bridges_meta.append({
                "wayId": ws["wayId"],
                "name": nm or f"Bridge {len(bridges_meta) + 1}",
                "sStart": round(s0, 1),
                "sEnd": round(s1 % total_len, 1),
                "sMid": round(mid_s, 1),
                "widthM": round(ws["width"], 1),
                "lengthM": round(max(12.0, s1 - s0), 1),
            })

        span_len = max(1, i1 - i0 + 1)
        for k in range(span_len):
            idx = (i0 + k) % sample_count
            half_width[idx] = w_half
            section_idx_arr[idx] = sec_i
            if ws["bridge"]:
                bridge[idx] = 1.0
            if ws["wayId"] == KARUSSELL_WAY_ID:
                t = k / max(1, span_len - 1)
                # Smooth ramp in/out over first & last 12% of the bowl
                env = min(1.0, t / 0.14, (1.0 - t) / 0.14)
                karussell[idx] = max(karussell[idx], env * env * (3 - 2 * env))
            elif ws["wayId"] == MINI_KARUSSELL_WAY_ID:
                t = k / max(1, span_len - 1)
                env = min(1.0, t / 0.16, (1.0 - t) / 0.16)
                karussell[idx] = max(karussell[idx], 0.72 * env * env * (3 - 2 * env))

            if nm_low in CATCH_FENCE_SECTIONS or ws["bridge"]:
                fence_l[idx] = 1.0
                fence_r[idx] = 1.0
            if nm_low in GRAFFITI_SECTIONS:
                graffiti[idx] = 0.85

    # Smooth width transitions so no sudden steps between OSM ways
    half_width = gaussian_filter1d(half_width, sigma=3.5, mode="wrap")

    # Derive kerbs from curvature + famous named sections
    for i in range(sample_count):
        c = curvature[i]
        nm_low = sections_meta[section_idx_arr[i]]["name"].lower() if sections_meta else ""
        in_kerb_sec = nm_low in KERB_SECTIONS
        if c < -0.0042:  # left turn -> inside left, exit right
            kerb_l[i] = max(kerb_l[i], 1.0)
        elif c > 0.0042:  # right turn -> inside right, exit left
            kerb_r[i] = max(kerb_r[i], 1.0)
        if in_kerb_sec and abs(c) > 0.0022:
            if c < 0:
                kerb_l[i] = 1.0
                kerb_r[i] = max(kerb_r[i], 0.75)
            else:
                kerb_r[i] = 1.0
                kerb_l[i] = max(kerb_l[i], 0.75)
        # Also mark outer high-speed catch fence on tight turns
        if abs(c) > 0.008:
            if c < 0:
                fence_r[i] = max(fence_r[i], 0.9)
            else:
                fence_l[i] = max(fence_l[i], 0.9)
        # Extra graffiti at Breidscheid/Brünnchen/Karussell
        if nm_low == "breidscheid":
            graffiti[i] = 1.0
        elif nm_low == "brünnchen":
            graffiti[i] = 0.95

    kerb_l = gaussian_filter1d(kerb_l, sigma=1.4, mode="wrap")
    kerb_r = gaussian_filter1d(kerb_r, sigma=1.4, mode="wrap")
    fence_l = gaussian_filter1d(fence_l, sigma=2.5, mode="wrap")
    fence_r = gaussian_filter1d(fence_r, sigma=2.5, mode="wrap")
    graffiti = gaussian_filter1d(graffiti, sigma=3.0, mode="wrap")

    # Gentle normal superelevation banking (inward tilt: left turn negative cur => left side lower => +bank?)
    # roadElevationAt: y + sin(bank) * lat. If lat < 0 is left:
    # For left turn (cur < 0), left side should be LOWER => sin(bank) * (-1) < 0 => bank > 0.
    bank = np.clip(-curvature * 3.8, -0.068, 0.068)
    bank = gaussian_filter1d(bank, sigma=2.2, mode="wrap")

    # Deduplicate consecutive same-named sections while preserving order
    merged_sections: list[dict] = []
    for sec in sections_meta:
        if merged_sections and merged_sections[-1]["name"] == sec["name"]:
            merged_sections[-1]["sEnd"] = sec["sEnd"]
            mid_s = (merged_sections[-1]["sStart"] + merged_sections[-1]["sEnd"]) * 0.5
            merged_sections[-1]["sMid"] = round(mid_s, 1)
            merged_sections[-1]["kmMark"] = round(mid_s / 1000.0, 2)
        else:
            merged_sections.append(sec)

    # Pack 16 floats per sample:
    # [x, y, z, tx, ty, tz, rx, rz, halfWidth, curvature, bank, karussell, bridge, kerbL, kerbR, flagsPacked]
    # flagsPacked encodes: catchFenceL (quantized 0..1 -> bits 0..7), catchFenceR (bits 8..15),
    # graffiti (bits 16..23) as an exact float-safe packed integer (< 2^24)
    fl_q = np.clip(np.round(fence_l * 15.0), 0, 15).astype(np.int32)
    fr_q = np.clip(np.round(fence_r * 15.0), 0, 15).astype(np.int32)
    gr_q = np.clip(np.round(graffiti * 15.0), 0, 15).astype(np.int32)
    sec_q = np.clip(section_idx_arr, 0, 255).astype(np.int32)
    flags_packed = (fl_q + fr_q * 16 + gr_q * 256 + sec_q * 4096).astype(np.float32)

    buf = np.zeros((sample_count, 16), dtype=np.float32)
    buf[:, 0] = x_uni
    buf[:, 1] = y_uni
    buf[:, 2] = z_uni
    buf[:, 3] = tx
    buf[:, 4] = ty
    buf[:, 5] = tz
    buf[:, 6] = rx
    buf[:, 7] = rz
    buf[:, 8] = half_width
    buf[:, 9] = curvature
    buf[:, 10] = bank
    buf[:, 11] = karussell
    buf[:, 12] = bridge
    buf[:, 13] = kerb_l
    buf[:, 14] = kerb_r
    buf[:, 15] = flags_packed

    out_bin = OUT_DIR / "track_samples.bin"
    out_bin.write_bytes(buf.tobytes())
    print(f"[out] Wrote {out_bin.name}: {buf.shape} ({out_bin.stat().st_size / 1024:.1f} KB)")

    # KM Markers 1..20 km
    km_markers = []
    for km in range(1, 21):
        s_km = km * 1000.0
        if s_km < total_len:
            idx = int(round(s_km / spacing)) % sample_count
            km_markers.append({
                "km": km,
                "s": round(s_km, 1),
                "x": round(float(x_uni[idx]), 2),
                "y": round(float(y_uni[idx]), 2),
                "z": round(float(z_uni[idx]), 2),
                "elevationM": round(float(ele_uni[idx]), 1),
            })

    meta = {
        "name": "Nürburgring Nordschleife",
        "originLat": LAT0,
        "originLon": LON0,
        "baseElevationM": BASE_ELE,
        "totalLength": round(total_len, 2),
        "sampleSpacing": round(spacing, 5),
        "sampleCount": sample_count,
        "floatsPerSample": 16,
        "minElevationM": round(float(ele_uni.min()), 1),
        "maxElevationM": round(float(ele_uni.max()), 1),
        "maxGradePct": round(max_grade_pct, 1),
        "sections": merged_sections,
        "bridges": bridges_meta,
        "kmMarkers": km_markers,
        "demConfig": {
            "originX": DEM_ORIGIN_X,
            "originZ": DEM_ORIGIN_Z,
            "sizeM": DEM_SIZE,
            "gridRes": DEM_OUT_RES,
            "baseEle": BASE_ELE,
        },
    }
    (OUT_DIR / "track_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[out] Wrote track_meta.json ({len(merged_sections)} sections, {len(bridges_meta)} bridges)")
    return buf, meta


def build_dem(castle_xz: tuple[float, float] | None):
    print(f"[eudem] Querying {DEM_QUERY_RES}x{DEM_QUERY_RES} Eifel DEM grid ({DEM_SIZE:.0f}m x {DEM_SIZE:.0f}m)...")
    xs = np.linspace(DEM_ORIGIN_X, DEM_ORIGIN_X + DEM_SIZE, DEM_QUERY_RES)
    zs = np.linspace(DEM_ORIGIN_Z, DEM_ORIGIN_Z + DEM_SIZE, DEM_QUERY_RES)

    coords = []
    for iz in range(DEM_QUERY_RES):
        for ix in range(DEM_QUERY_RES):
            coords.append(xz_to_latlon(float(xs[ix]), float(zs[iz])))

    eles = np.array(fetch_elevation_batches("dem48", coords), dtype=np.float64).reshape((DEM_QUERY_RES, DEM_QUERY_RES))
    eles = gaussian_filter(eles, sigma=0.7)

    # Upsample smoothly via bicubic interpolation to 256x256
    factor = DEM_OUT_RES / DEM_QUERY_RES
    dem = zoom(eles, factor, order=3).astype(np.float32)
    dem = dem[:DEM_OUT_RES, :DEM_OUT_RES]
    # Convert to world Y relative to BASE_ELE (320m)
    dem_y = dem - BASE_ELE

    # Ensure Burg Nürburg volcanic basalt cone peaks accurately at 678m ASL (y = 358m)
    if castle_xz is not None:
        cx, cz = castle_xz
        ox = np.linspace(DEM_ORIGIN_X, DEM_ORIGIN_X + DEM_SIZE, DEM_OUT_RES)
        oz = np.linspace(DEM_ORIGIN_Z, DEM_ORIGIN_Z + DEM_SIZE, DEM_OUT_RES)
        gx, gz = np.meshgrid(ox, oz)
        dist = np.hypot(gx - cx, gz - cz)
        # Sharp volcanic basalt cone boost blending smoothly within 180m radius
        cone_target = 678.0 - BASE_ELE
        current_at_castle = float(dem_y[np.argmin(np.abs(oz - cz)), np.argmin(np.abs(ox - cx))])
        if current_at_castle < cone_target - 2.0:
            boost = (cone_target - current_at_castle) * np.exp(-(dist / 105.0) ** 2)
            dem_y = dem_y + boost.astype(np.float32)
            print(f"[dem] Boosted Burg Nürburg basalt summit: {current_at_castle + BASE_ELE:.1f}m -> {cone_target + BASE_ELE:.1f}m ASL")

    out_dem = OUT_DIR / "eifel_dem.bin"
    out_dem.write_bytes(dem_y.astype(np.float32).tobytes())
    print(f"[out] Wrote {out_dem.name}: {dem_y.shape}, y=[{dem_y.min():.1f}, {dem_y.max():.1f}] ({out_dem.stat().st_size / 1024:.1f} KB)")
    return dem_y


def sample_dem_py(dem_y: np.ndarray, wx: float, wz: float) -> float:
    fx = (wx - DEM_ORIGIN_X) / DEM_SIZE * (DEM_OUT_RES - 1)
    fz = (wz - DEM_ORIGIN_Z) / DEM_SIZE * (DEM_OUT_RES - 1)
    fx = max(0.0, min(DEM_OUT_RES - 1.001, fx))
    fz = max(0.0, min(DEM_OUT_RES - 1.001, fz))
    x0, z0 = int(fx), int(fz)
    tx, tz = fx - x0, fz - z0
    v00 = dem_y[z0, x0]
    v10 = dem_y[z0, x0 + 1]
    v01 = dem_y[z0 + 1, x0]
    v11 = dem_y[z0 + 1, x0 + 1]
    return float((v00 * (1 - tx) + v10 * tx) * (1 - tz) + (v01 * (1 - tx) + v11 * tx) * tz)


def build_world_and_forest(track_buf: np.ndarray, dem_y: np.ndarray, castle_data: dict, forest_data: dict, gp_data: dict, bldg_data: dict, landcover_data: dict):
    # 1. Parse Burg Nürburg polygon (way 31010481)
    castle_poly = []
    castle_center = (0.0, 0.0)
    for e in castle_data.get("elements", []):
        if e.get("id") == 31010481 and "geometry" in e:
            pts = [latlon_to_xz(p["lat"], p["lon"]) for p in e["geometry"]]
            if len(pts) > 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.5:
                pts.pop()
            castle_poly = [[round(x, 2), round(z, 2)] for x, z in pts]
            cx = sum(p[0] for p in pts) / len(pts)
            cz = sum(p[1] for p in pts) / len(pts)
            castle_center = (cx, cz)
            break

    # 2. Parse GP-Strecke centerline (rel 38567)
    gp_nodes = {e["id"]: (e["lat"], e["lon"]) for e in gp_data.get("elements", []) if e["type"] == "node"}
    gp_ways = {e["id"]: e for e in gp_data.get("elements", []) if e["type"] == "way"}
    gp_polylines = []
    for e in gp_data.get("elements", []):
        if e["type"] == "way":
            pts = []
            for nid in e.get("nodes", []):
                if nid in gp_nodes:
                    x, z = latlon_to_xz(*gp_nodes[nid])
                    y = sample_dem_py(dem_y, x, z)
                    pts.append([round(x, 1), round(y, 1), round(z, 1)])
            if len(pts) >= 2:
                gp_polylines.append({
                    "name": e.get("tags", {}).get("name", ""),
                    "pts": pts,
                })

    # 3. Parse Eifel village buildings + grandstands (keep up to 750 closest to track/castle)
    track_xz = track_buf[::4, [0, 2]]
    buildings = []
    grandstands = []

    eifel_walls = ["#ede5d0", "#dfd6be", "#cfc6ae", "#e8dfca", "#d8ccb0", "#c9c4b8"]
    eifel_roofs = ["#2b2f34", "#36393d", "#262a2e", "#3d3b38", "#4d382c"]

    for idx, e in enumerate(bldg_data.get("elements", [])):
        if e["type"] != "way" or "geometry" not in e:
            continue
        geom = e["geometry"]
        if len(geom) < 3:
            continue
        pts = [latlon_to_xz(p["lat"], p["lon"]) for p in geom]
        if len(pts) > 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.5:
            pts.pop()
        cx = sum(p[0] for p in pts) / len(pts)
        cz = sum(p[1] for p in pts) / len(pts)
        if abs(cx) > DEM_HALF_SIZE - 120 or abs(cz) > DEM_HALF_SIZE - 120:
            continue

        # Approximate OBB from longest edge
        best_len = 0.0
        best_ang = 0.0
        for i in range(len(pts)):
            x1, z1 = pts[i]
            x2, z2 = pts[(i + 1) % len(pts)]
            l = math.hypot(x2 - x1, z2 - z1)
            if l > best_len:
                best_len = l
                best_ang = math.atan2(z2 - z1, x2 - x1)
        ca, sa = math.cos(-best_ang), math.sin(-best_ang)
        local_x = [(p[0] - cx) * ca - (p[1] - cz) * sa for p in pts]
        local_z = [(p[0] - cx) * sa + (p[1] - cz) * ca for p in pts]
        w = max(4.5, min(95.0, max(local_x) - min(local_x)))
        d = max(4.5, min(70.0, max(local_z) - min(local_z)))

        tags = e.get("tags", {})
        try:
            levels = float(str(tags.get("building:levels", "2")).split()[0])
        except ValueError:
            levels = 2.0
        h = max(3.5, min(28.0, levels * 3.1 + 1.2))
        y = sample_dem_py(dem_y, cx, cz)

        d_track = float(np.min(np.hypot(track_xz[:, 0] - cx, track_xz[:, 1] - cz)))
        d_castle = math.hypot(cx - castle_center[0], cz - castle_center[1])
        # Never place buildings overlapping the Nordschleife tarmac corridor!
        if d_track < 24.0:
            continue
        if d_track > 900 and d_castle > 650:
            continue

        rec = {
            "x": round(cx, 1),
            "y": round(y, 1),
            "z": round(cz, 1),
            "w": round(w, 1),
            "d": round(d, 1),
            "h": round(h, 1),
            "yaw": round(-best_ang, 3),
            "color": tags.get("building:colour", eifel_walls[idx % len(eifel_walls)]),
            "roof": tags.get("roof:colour", eifel_roofs[idx % len(eifel_roofs)]),
            "dist": d_track,
        }
        if tags.get("building") == "grandstand" or "tribüne" in tags.get("name", "").lower():
            grandstands.append(rec)
        else:
            buildings.append(rec)

    buildings.sort(key=lambda b: b["dist"])
    buildings = buildings[:720]
    for b in buildings:
        b.pop("dist", None)
    for g in grandstands:
        g.pop("dist", None)

    # 5. Append individual OSM mapped trees (`natural=tree`) outside track tarmac
    osm_trees = []
    for e in landcover_data.get("elements", []):
        if e.get("type") == "node" and e.get("tags", {}).get("natural") == "tree":
            tx, tz = latlon_to_xz(e["lat"], e["lon"])
            if abs(tx) > DEM_HALF_SIZE - 80 or abs(tz) > DEM_HALF_SIZE - 80:
                continue
            d_t = float(np.min(np.hypot(track_xz[:, 0] - tx, track_xz[:, 1] - tz)))
            if d_t < 11.0:
                continue
            lt = e.get("tags", {}).get("leaf_type", "")
            kind = 0 if lt == "needleleaved" else 1 if lt == "broadleaved" else 2
            osm_trees.append([round(tx, 1), round(sample_dem_py(dem_y, tx, tz), 1), round(tz, 1), kind])

    world_json = {
        "castle": {
            "name": "Burg Nürburg",
            "x": round(castle_center[0], 2),
            "y": round(sample_dem_py(dem_y, castle_center[0], castle_center[1]), 2),
            "z": round(castle_center[1], 2),
            "elevationM": 678.0,
            "polygon": castle_poly,
        },
        "buildings": buildings,
        "grandstands": grandstands,
        "gpTrack": gp_polylines,
        "osmTrees": osm_trees,
    }
    (OUT_DIR / "nurburgring_world.json").write_text(json.dumps(world_json), encoding="utf-8")
    print(
        f"[out] Wrote nurburgring_world.json: castle pts={len(castle_poly)}, "
        f"buildings={len(buildings)}, grandstands={len(grandstands)}, gp_ways={len(gp_polylines)}, osmTrees={len(osm_trees)}"
    )

    # 6. Rasterize granular RGBA landcover_map.bin (256x256x4):
    #    R = conifer/spruce density
    #    G = deciduous/beech/oak/birch density
    #    B = bush/scrub/hedgerow density
    #    A = grass cut class (240=mowed short emerald turf, 150=wild tall meadow/farmland, 60=forest floor, 0=village/rock)
    def to_px(wx: float, wz: float) -> tuple[float, float]:
        px = (wx - DEM_ORIGIN_X) / DEM_SIZE * (DEM_OUT_RES - 1)
        py = (wz - DEM_ORIGIN_Z) / DEM_SIZE * (DEM_OUT_RES - 1)
        return (px, py)

    img_con = Image.new("L", (DEM_OUT_RES, DEM_OUT_RES), 0)
    img_dec = Image.new("L", (DEM_OUT_RES, DEM_OUT_RES), 0)
    img_bsh = Image.new("L", (DEM_OUT_RES, DEM_OUT_RES), 0)
    img_cut = Image.new("L", (DEM_OUT_RES, DEM_OUT_RES), 150)  # default wild meadow/countryside
    d_con = ImageDraw.Draw(img_con)
    d_dec = ImageDraw.Draw(img_dec)
    d_bsh = ImageDraw.Draw(img_bsh)
    d_cut = ImageDraw.Draw(img_cut)

    forest_count = 0
    def draw_poly_or_line(geom, tags):
        nonlocal forest_count
        pts = [to_px(*latlon_to_xz(p["lat"], p["lon"])) for p in geom]
        if len(pts) < 2:
            return
        lu = tags.get("landuse", "")
        nat = tags.get("natural", "")
        bar = tags.get("barrier", "")
        lt = tags.get("leaf_type", "")
        is_closed = len(pts) >= 3 and (pts[0] == pts[-1] or lu or nat in ("wood", "scrub", "grassland"))

        if lu in ("forest",) or nat in ("wood",):
            forest_count += 1
            if is_closed:
                if lt == "needleleaved":
                    d_con.polygon(pts, fill=240)
                    d_dec.polygon(pts, fill=35)
                elif lt == "broadleaved":
                    d_dec.polygon(pts, fill=240)
                    d_con.polygon(pts, fill=25)
                else:
                    # Mixed Eifel forest: lush Norway spruce + beech/oak/birch mix
                    d_con.polygon(pts, fill=205)
                    d_dec.polygon(pts, fill=145)
                d_cut.polygon(pts, fill=60)
                # Subtle bush border along forest perimeter
                d_bsh.line(pts + [pts[0]], fill=165, width=2)
        elif nat == "tree_row":
            d_dec.line(pts, fill=235, width=2)
            d_bsh.line(pts, fill=120, width=2)
        elif nat == "scrub":
            if is_closed:
                d_bsh.polygon(pts, fill=235)
            else:
                d_bsh.line(pts, fill=235, width=2)
        elif bar == "hedge":
            d_bsh.line(pts, fill=245, width=2)
        elif lu == "grass" and is_closed:
            d_cut.polygon(pts, fill=240)  # Short mowed emerald turf!
            d_con.polygon(pts, fill=0)
            d_dec.polygon(pts, fill=0)
        elif lu in ("meadow", "farmland", "pasture") or nat == "grassland":
            if is_closed:
                d_cut.polygon(pts, fill=150)  # Tall wild uncut meadow/field!
                d_con.polygon(pts, fill=0)
                d_dec.polygon(pts, fill=0)

    for e in forest_data.get("elements", []):
        tags = e.get("tags", {})
        if e["type"] == "way" and "geometry" in e:
            draw_poly_or_line(e["geometry"], tags)
        elif e["type"] == "relation" and "members" in e:
            for m in e["members"]:
                if m.get("role") == "outer" and "geometry" in m:
                    draw_poly_or_line(m["geometry"], tags)

    for e in landcover_data.get("elements", []):
        tags = e.get("tags", {})
        if e["type"] == "way" and "geometry" in e:
            draw_poly_or_line(e["geometry"], tags)

    # Clear track corridor tarmac & paint mowed emerald trackside verge strip!
    for i in range(0, len(track_buf), 2):
        px, py = to_px(float(track_buf[i, 0]), float(track_buf[i, 2]))
        d_con.ellipse((px - 1.1, py - 1.1, px + 1.1, py + 1.1), fill=0)
        d_dec.ellipse((px - 1.1, py - 1.1, px + 1.1, py + 1.1), fill=0)
        d_cut.ellipse((px - 1.3, py - 1.3, px + 1.3, py + 1.3), fill=240)

    # Clear Burg Nürburg rocky summit
    cpx, cpy = to_px(castle_center[0], castle_center[1])
    d_con.ellipse((cpx - 3.4, cpy - 3.4, cpx + 3.4, cpy + 3.4), fill=0)
    d_dec.ellipse((cpx - 3.4, cpy - 3.4, cpx + 3.4, cpy + 3.4), fill=0)
    d_bsh.ellipse((cpx - 2.6, cpy - 2.6, cpx + 2.6, cpy + 2.6), fill=0)
    d_cut.ellipse((cpx - 3.2, cpy - 3.2, cpx + 3.2, cpy + 3.2), fill=15)

    # Clear village footprints
    for b in buildings[:350]:
        bpx, bpy = to_px(b["x"], b["z"])
        d_con.ellipse((bpx - 0.9, bpy - 0.9, bpx + 0.9, bpy + 0.9), fill=0)
        d_dec.ellipse((bpx - 0.9, bpy - 0.9, bpx + 0.9, bpy + 0.9), fill=0)
        d_cut.ellipse((bpx - 0.8, bpy - 0.8, bpx + 0.8, bpy + 0.8), fill=25)

    arr_con = np.clip(gaussian_filter(np.array(img_con, dtype=np.float32), sigma=0.7), 0, 255).astype(np.uint8)
    arr_dec = np.clip(gaussian_filter(np.array(img_dec, dtype=np.float32), sigma=0.8), 0, 255).astype(np.uint8)
    arr_bsh = np.clip(gaussian_filter(np.array(img_bsh, dtype=np.float32), sigma=0.6), 0, 255).astype(np.uint8)
    arr_cut = np.clip(gaussian_filter(np.array(img_cut, dtype=np.float32), sigma=0.5), 0, 255).astype(np.uint8)

    rgba = np.stack([arr_con, arr_dec, arr_bsh, arr_cut], axis=-1)
    (OUT_DIR / "landcover_map.bin").write_bytes(rgba.tobytes())

    # Legacy forest_mask.bin = max(conifer, deciduous)
    combined = np.maximum(arr_con, arr_dec)
    out_forest = OUT_DIR / "forest_mask.bin"
    out_forest.write_bytes(combined.tobytes())
    print(
        f"[out] Wrote landcover_map.bin (256x256x4): conifer={np.mean(arr_con>90)*100:.1f}%, "
        f"decid={np.mean(arr_dec>90)*100:.1f}%, bush={np.mean(arr_bsh>90)*100:.1f}%, "
        f"mowedGrass={np.mean(arr_cut>200)*100:.1f}%"
    )


def main():
    t0 = time.time()
    print("=== Nürburgring Nordschleife Real-World Data Baker ===")

    # 1. Nordschleife Relation 38566
    osm_rel = overpass_query(
        "nordschleife_rel",
        "[out:json][timeout:45];rel(38566);out body;>;out body;",
    )
    track_buf, meta = build_track_data(osm_rel)

    # 2. Castle polygon (way 31010481)
    castle_data = overpass_query(
        "castle_nurburg",
        "[out:json][timeout:30];way(31010481);out geom;",
    )
    castle_xz = None
    for e in castle_data.get("elements", []):
        if e.get("id") == 31010481 and "geometry" in e:
            pts = [latlon_to_xz(p["lat"], p["lon"]) for p in e["geometry"]]
            castle_xz = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            print(f"[castle] Burg Nürburg at local XZ=({castle_xz[0]:.1f}, {castle_xz[1]:.1f})")

    # 3. 2D Eifel DEM Grid (48x48 -> 256x256)
    dem_y = build_dem(castle_xz)

    # 4. GP-Strecke (rel 38567)
    gp_data = overpass_query(
        "gp_strecke",
        "[out:json][timeout:30];rel(38567);out body;>;out body;",
    )

    # 5. Buildings & Grandstands in Nürburgring basin
    bldg_data = overpass_query(
        "buildings",
        '[out:json][timeout:45];(way["building"](50.328,6.922,50.382,7.015););out geom;',
    )

    # 6. Forests & Woods across DEM basin
    forest_data = overpass_query(
        "forests",
        '[out:json][timeout:45];(way["landuse"="forest"](50.320,6.915,50.390,7.022);way["natural"="wood"](50.320,6.915,50.390,7.022);rel["landuse"="forest"](50.320,6.915,50.390,7.022);rel["natural"="wood"](50.320,6.915,50.390,7.022););out geom;',
    )

    # 7. Granular vegetation: mowed grass vs wild meadows, bushes/scrub, hedgerows, tree rows, individual trees
    landcover_data = overpass_query(
        "landcover",
        '[out:json][timeout:45];(way["landuse"~"grass|meadow|farmland|pasture"](50.320,6.915,50.390,7.022);way["natural"~"scrub|grassland|heath|tree_row"](50.320,6.915,50.390,7.022);way["barrier"="hedge"](50.320,6.915,50.390,7.022);node["natural"="tree"](50.320,6.915,50.390,7.022););out geom;',
    )

    build_world_and_forest(track_buf, dem_y, castle_data, forest_data, gp_data, bldg_data, landcover_data)

    print("\n=== VERIFICATION SUMMARY ===")
    print(f"Total Length:   {meta['totalLength']:.1f} m  (target: 20,700 - 20,860 m)")
    print(f"Elevation:      {meta['minElevationM']:.1f} m -> {meta['maxElevationM']:.1f} m ASL  (delta: {meta['maxElevationM'] - meta['minElevationM']:.1f} m)")
    print(f"Max Grade:      {meta['maxGradePct']:.1f}%")
    print(f"Named Sections: {len(meta['sections'])}")
    for s in meta["sections"]:
        print(f"  {s['kmMark']:5.2f} km | {s['elevationM']:5.1f} m | {s['widthM']:4.1f} m | {s['name']}")
    print(f"Elapsed:        {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
