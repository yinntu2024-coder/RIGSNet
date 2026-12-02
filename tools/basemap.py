"""Minimal OpenStreetMap basemap for matplotlib axes in lon/lat (no cartopy/contextily needed).

Tiles are cached in results/plot_data/tiles/<z>/<x>/<y>.png. Map data (c) OpenStreetMap contributors (ODbL);
the figure caption must carry this attribution. Panels span a few km, so the Web-Mercator image is placed with
a linear lon/lat extent (distortion < 0.1 px at these scales).
"""
import io
import math
import os
import time

import numpy as np
import requests
from PIL import Image

CACHE = "results/plot_data/tiles"
URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
HEADERS = {"User-Agent": "academic-figure-script/1.0 (small one-off render, cached)"}


def _xy(lon, lat, z):
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def _lonlat(x, y, z):
    n = 2 ** z
    return x / n * 360.0 - 180.0, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def _tile(z, x, y):
    p = os.path.join(CACHE, str(z), str(x), f"{y}.png")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        r = requests.get(URL.format(z=z, x=x, y=y), headers=HEADERS, timeout=30)
        r.raise_for_status()
        open(p, "wb").write(r.content)
        time.sleep(0.2)
    return Image.open(p).convert("RGB")


def add_basemap(ax, lon_min, lon_max, lat_min, lat_max, max_tiles=36, fade=0.25):
    """Draw OSM tiles covering the box behind everything (zorder 0); highest zoom with <= max_tiles tiles."""
    for z in range(18, 5, -1):
        x0, y0 = _xy(lon_min, lat_max, z); x1, y1 = _xy(lon_max, lat_min, z)
        tx0, ty0, tx1, ty1 = int(x0), int(y0), int(x1), int(y1)
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= max_tiles:
            break
    img = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256))
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            img.paste(_tile(z, tx, ty), ((tx - tx0) * 256, (ty - ty0) * 256))
    a = np.asarray(img).astype(float) / 255.0
    a = 1.0 - (1.0 - fade) * (1.0 - a)          # lighten so trajectories stay readable
    w, n = _lonlat(tx0, ty0, z); e, s = _lonlat(tx1 + 1, ty1 + 1, z)
    ax.imshow(a, extent=(w, e, s, n), origin="upper", zorder=0, interpolation="bilinear")
    ax.set_xlim(lon_min, lon_max); ax.set_ylim(lat_min, lat_max)
    return z


# ---------------------------------------------------------------- local tangent plane <-> lon/lat, map axes
WGS84_A, WGS84_E2 = 6378137.0, 6.69437999014e-3


def to_lonlat(xy, meta):
    """Inverse of aistraj.data.preprocess.tangent_plane (exact: the projection is linear in lon and lat)."""
    phi0 = np.radians(meta["lat0"]); s2 = np.sin(phi0) ** 2
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * s2)
    m = WGS84_A * (1.0 - WGS84_E2) / (1.0 - WGS84_E2 * s2) ** 1.5
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([meta["lon0"] + np.degrees(xy[..., 0] / (n * np.cos(phi0))),
                     meta["lat0"] + np.degrees(xy[..., 1] / m)], -1)


def _dms(v, hemi):
    h = hemi[0] if v >= 0 else hemi[1]; v = abs(v)
    d = int(v); mi = int((v - d) * 60); se = (v - d - mi / 60) * 3600
    if se >= 59.95:
        mi += 1; se = 0.0
    if mi == 60:
        d += 1; mi = 0
    return f"{d}°{mi:02d}′{se:04.1f}″{h}"


def geo_axes(ax, meta, centre_xy, half_m, fontsize=10, nx=2, ny=3, scalebar=True, scalebar_loc="lower right"):
    """Square map window of half-width half_m (metres) around centre_xy (tangent-plane metres): OSM background,
    equal-metre aspect, D-M-S tick labels and a scale bar. Returns the OSM zoom level."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    cx, cy = to_lonlat(np.asarray(centre_xy, dtype=np.float64), meta)
    lo = to_lonlat(np.asarray(centre_xy) - half_m, meta); hi = to_lonlat(np.asarray(centre_xy) + half_m, meta)
    z = add_basemap(ax, lo[0], hi[0], lo[1], hi[1])
    k = np.cos(np.radians(cy))
    ax.set_aspect(1.0 / k)
    ax.xaxis.set_major_locator(MaxNLocator(nx)); ax.yaxis.set_major_locator(MaxNLocator(ny))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: _dms(v, "EW")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: _dms(v, "NS")))
    ax.tick_params(labelsize=fontsize)
    for t in ax.get_yticklabels():
        t.set_rotation(90); t.set_va("center")
    if scalebar:
        span = 2 * half_m * 0.3
        e = 10 ** np.floor(np.log10(span)); L = e * (5 if span / e >= 5 else 2 if span / e >= 2 else 1)
        x1 = np.asarray(centre_xy[0]) + half_m * 0.9
        y = np.asarray(centre_xy[1]) + half_m * (0.82 if scalebar_loc.startswith("upper") else -0.88)
        (ax0, ay), (ax1, _) = to_lonlat(np.array([[x1 - L, y], [x1, y]]), meta)
        ax.plot([ax0, ax1], [ay, ay], "k-", lw=2.2, zorder=6, solid_capstyle="butt")
        ty = to_lonlat(np.array([x1, y + half_m * 0.04]), meta)[1]
        ax.text((ax0 + ax1) / 2, ty, f"{L:g} m", ha="center", va="bottom", fontsize=fontsize, zorder=6)
    return z
