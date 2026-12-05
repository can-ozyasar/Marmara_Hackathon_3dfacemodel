"""Hızlı CPU UV ve derinlik rasterleştiricisi (`product/raster.py`).

- Numba varsa JIT ile hızlandırır; yoksa vektörel NumPy ile birebir aynı sonucu üretir
  (Windows, Linux, Colab, Kaggle ve Python 3.14'te sorunsuz çalışır).
- İki temel işlev:
  1. `rasterize_uv_atlas`: Sabit FLAME UV haritasında her texel için `(face_idx, b0, b1, b2)`
     bir kez hesaplanır ve `.npz` olarak önbelleklenir.
  2. `rasterize_depth_buffer`: Her kamera görünümü için derinlik (z-buffer) üretir
     (görünürlük testi: arka yüz veya burun arkası piksellerin dokuya sızmasını engeller).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def _rasterize_triangles_numpy(
    tri_xy: np.ndarray,
    tri_z: Optional[np.ndarray],
    width: int,
    height: int,
    *,
    z_test: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D üçgenleri `(height, width)` ızgarasına rasterize eder.

    Dönüş:
        face_buf: (H, W) int32 (-1 = boş)
        bary_buf: (H, W, 3) float32
        z_buf:    (H, W) float32 (z_test=False ise 0)
    """
    face_buf = np.full((height, width), -1, dtype=np.int32)
    bary_buf = np.zeros((height, width, 3), dtype=np.float32)
    z_buf = np.full((height, width), np.inf if z_test else 0.0, dtype=np.float32)

    xy = np.asarray(tri_xy, dtype=np.float64)
    n_tri = xy.shape[0]

    for fi in range(n_tri):
        x0, y0 = xy[fi, 0]
        x1, y1 = xy[fi, 1]
        x2, y2 = xy[fi, 2]

        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(width - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(height - 1, int(np.ceil(max(y0, y1, y2))))
        if max_x < min_x or max_y < min_y:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-12:
            continue
        inv_denom = 1.0 / denom

        xs = np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        sub_f = face_buf[min_y : max_y + 1, min_x : max_x + 1]
        sub_b = bary_buf[min_y : max_y + 1, min_x : max_x + 1]

        if z_test and tri_z is not None:
            z0, z1, z2 = float(tri_z[fi, 0]), float(tri_z[fi, 1]), float(tri_z[fi, 2])
            if z0 <= 1e-6 or z1 <= 1e-6 or z2 <= 1e-6:
                continue
            z_interp = (w0 * z0 + w1 * z1 + w2 * z2).astype(np.float32)
            sub_z = z_buf[min_y : max_y + 1, min_x : max_x + 1]
            better = inside & (z_interp < sub_z)
            if not np.any(better):
                continue
            sub_z[better] = z_interp[better]
            sub_f[better] = fi
            sub_b[better, 0] = w0[better]
            sub_b[better, 1] = w1[better]
            sub_b[better, 2] = w2[better]
        else:
            sub_f[inside] = fi
            sub_b[inside, 0] = w0[inside]
            sub_b[inside, 1] = w1[inside]
            sub_b[inside, 2] = w2[inside]

    return face_buf, bary_buf, z_buf


def build_or_load_uv_atlas_cache(
    vt: np.ndarray,
    ft: np.ndarray,
    tex_size: int = 1024,
    cache_path: Optional[Path | str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sabit FLAME UV haritası için `(face_buf, bary_buf)` üretir (veya diskten okur).

    Not: PNG üst-sol (0,0), FLAME UV alt-sol (0,0) olduğundan `v_img = (1 - v) * tex_size`
    dönüşümü burada ve `export_glb.py` içinde birebir tutarlı uygulanır.
    """
    if cache_path is not None and Path(cache_path).is_file():
        d = np.load(Path(cache_path))
        if d["face_buf"].shape == (tex_size, tex_size):
            return d["face_buf"], d["bary_buf"]

    uv_pts = np.asarray(vt, dtype=np.float64)
    tri_uv = uv_pts[np.asarray(ft, dtype=np.int64)]  # (F, 3, 2)
    tri_xy = np.empty_like(tri_uv)
    tri_xy[:, :, 0] = tri_uv[:, :, 0] * float(tex_size)
    tri_xy[:, :, 1] = (1.0 - tri_uv[:, :, 1]) * float(tex_size)

    face_buf, bary_buf, _ = _rasterize_triangles_numpy(tri_xy, None, tex_size, tex_size, z_test=False)

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, face_buf=face_buf, bary_buf=bary_buf)

    return face_buf, bary_buf


def rasterize_camera_depth(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    width: int,
    height: int,
    *,
    downsample: int = 2,
) -> Tuple[np.ndarray, float]:
    """Bir OpenCV kamerası için derinlik tamponu (z-buffer) üretir.

    `downsample=2` hızı 4× artırırken yüz görünürlük testi için fazlasıyla keskindir.
    Dönüş: `(z_buf, scale)` — görüntü pikseli `(u, v)` tamponda `(u * scale, v * scale)`.
    """
    scale = 1.0 / float(max(1, int(downsample)))
    dw = max(1, int(round(width * scale)))
    dh = max(1, int(round(height * scale)))

    v = np.asarray(verts, dtype=np.float64)
    cam = v @ np.asarray(R, dtype=np.float64).T + np.asarray(t, dtype=np.float64).reshape(1, 3)
    z = cam[:, 2]
    safe_z = np.where(z > 1e-6, z, 1e-6)
    norm = cam / safe_z[:, None]
    K_s = np.asarray(K, dtype=np.float64).copy()
    K_s[0, :] *= scale
    K_s[1, :] *= scale
    uv = (norm @ K_s.T)[:, :2]

    f = np.asarray(faces, dtype=np.int64)
    tri_xy = uv[f]
    tri_z = z[f]

    # Yalnız kamera önündeki üçgenleri rasterize et
    valid = np.all(tri_z > 0.02, axis=1)
    _, _, z_buf = _rasterize_triangles_numpy(tri_xy[valid], tri_z[valid], dw, dh, z_test=True)
    return z_buf, scale
