"""Çoklu fotoğraftan görünürlük ağırlıklı UV doku pişirme (`product/texture_bake.py`).

Yarışma A2 kuralı:
- Doku %100 kişinin KENDİ fotoğraflarından gelir (üretken/sentetik albedo YASAK).
- Adımlar:
  1. Sabit FLAME UV atlasında her texel'in 3D konum ve yüz normalini hesapla.
  2. Her kamera görünümü için derinlik tamponu ile görünürlük testi (occlusion culling).
  3. Görüş açısı kosinüsü `max(0, dot(n, view_dir))^3` + kenar yumuşatma + ön/profil önceliği.
  4. Ön görünüme göre pozlama/renk dengeleme (kameralar arası dikiş izini azaltır).
  5. Görülemeyen bölgeleri (arka kafa, kulak arkası, boyun altı) komşu piksellerden
     çok ölçekli (push-pull) yayılımla dikişsiz doldur.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from product.raster import build_or_load_uv_atlas_cache, rasterize_camera_depth


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Alan ağırlıklı düzgün vertex normalleri `(V, 3)` üretir."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(norms, 1e-12)).astype(np.float32)


def _bilinear_sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """`(H, W, 3)` görüntüden `(N,)` piksel koordinatlarında çift doğrusal örnekleme."""
    h, w = img.shape[:2]
    x0 = np.clip(np.floor(u).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(v).astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    fx = (u - x0)[:, None]
    fy = (v - y0)[:, None]

    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]

    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    return top * (1.0 - fy) + bot * fy


def _push_pull_inpaint(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Boş texel'leri (`mask == False`) çok ölçekli piramit yayılımıyla dikişsiz doldurur."""
    if np.all(mask):
        return rgb

    # Piramit yukarıdan aşağıya ortalama yayılımı (saniyeler altında, pürüzsüz geçiş)
    h, w, _ = rgb.shape
    pyr_c: List[np.ndarray] = [rgb.astype(np.float32) * mask[:, :, None].astype(np.float32)]
    pyr_w: List[np.ndarray] = [mask.astype(np.float32)]

    cur_c, cur_w = pyr_c[0], pyr_w[0]
    while min(cur_c.shape[:2]) > 4:
        hh = (cur_c.shape[0] // 2) * 2
        ww = (cur_c.shape[1] // 2) * 2
        c2 = cur_c[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2, 3).sum(axis=(1, 3))
        w2 = cur_w[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2).sum(axis=(1, 3))
        pyr_c.append(c2)
        pyr_w.append(w2)
        cur_c, cur_w = c2, w2

    # En kaba seviyede ortalama cilt rengini çıkar
    total_w = float(pyr_w[-1].sum())
    if total_w > 1e-6:
        global_color = pyr_c[-1].sum(axis=(0, 1)) / total_w
    else:
        global_color = np.array([196.0, 162.0, 142.0], dtype=np.float32)

    coarse = np.where(
        pyr_w[-1][:, :, None] > 1e-6,
        pyr_c[-1] / np.maximum(pyr_w[-1][:, :, None], 1e-6),
        global_color[None, None, :],
    )

    for lvl in range(len(pyr_c) - 2, -1, -1):
        th, tw = pyr_c[lvl].shape[:2]
        up_im = Image.fromarray(np.clip(coarse, 0, 255).astype(np.uint8)).resize(
            (tw, th), resample=Image.Resampling.BILINEAR
        )
        up = np.asarray(up_im, dtype=np.float32)
        wl = pyr_w[lvl]
        has = wl > 1e-6
        obs = np.where(has[:, :, None], pyr_c[lvl] / np.maximum(wl[:, :, None], 1e-6), up)
        # Yumuşak kenar geçişi
        alpha = np.clip(wl, 0.0, 1.0)[:, :, None]
        coarse = alpha * obs + (1.0 - alpha) * up

    return np.clip(coarse, 0.0, 255.0).astype(np.uint8)


def bake_multiview_texture(
    verts: np.ndarray,
    faces: np.ndarray,
    vt: np.ndarray,
    ft: np.ndarray,
    cameras: Sequence[Dict[str, Any]],
    inputs_dir: Path | str,
    *,
    tex_size: int = 1024,
    atlas_cache_path: Optional[Path | str] = None,
    depth_margin_m: float = 0.008,
    depth_downsample: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Çoklu fotoğraflardan 2D UV doku (`(tex_size, tex_size, 3) uint8`) ve kapsama maskesi üretir."""
    face_buf, bary_buf = build_or_load_uv_atlas_cache(
        vt, ft, tex_size=tex_size, cache_path=atlas_cache_path
    )
    valid_uv = face_buf >= 0
    f_idx = face_buf[valid_uv]
    b = bary_buf[valid_uv]  # (N_tex, 3)

    v64 = np.asarray(verts, dtype=np.float64)
    f64 = np.asarray(faces, dtype=np.int64)
    vn = compute_vertex_normals(v64, f64).astype(np.float64)

    # Her geçerli texel'in 3D dünya konumu ve birim normali
    tri_v = v64[f64[f_idx]]  # (N_tex, 3, 3)
    tex_pos = np.einsum("ni,nij->nj", b, tri_v)
    tri_n = vn[f64[f_idx]]
    tex_nrm = np.einsum("ni,nij->nj", b, tri_n)
    tex_nrm /= np.maximum(np.linalg.norm(tex_nrm, axis=1, keepdims=True), 1e-12)

    n_tex = tex_pos.shape[0]
    in_root = Path(inputs_dir)

    # Görüş türü önceliği (fotoğraflar videodan daha net)
    kind_boost = {
        "front": 1.35,
        "right45": 1.15,
        "left45": 1.15,
        "right90": 1.05,
        "left90": 1.05,
        "video": 0.70,
    }

    per_view_samples: List[Tuple[np.ndarray, np.ndarray, str]] = []  # (colors, weights, kind)

    for cam in cameras:
        img_path = in_root / str(cam["image"])
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        h, w = rgb.shape[:2]

        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64).reshape(3)
        kind = str(cam.get("kind", "video"))

        # Kamera merkezi (dünya uzayında)
        cam_center = -R.T @ t
        view_dir = cam_center[None, :] - tex_pos
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-12)
        ndotv = np.sum(tex_nrm * view_dir, axis=1)

        # 3D -> 2D izdüşüm
        p_cam = tex_pos @ R.T + t[None, :]
        z = p_cam[:, 2]
        safe_z = np.where(z > 1e-6, z, 1e-6)
        uv = ((p_cam / safe_z[:, None]) @ K.T)[:, :2]
        u, v_coord = uv[:, 0], uv[:, 1]

        in_bounds = (
            (z > 0.05)
            & (ndotv > 0.12)
            & (u >= 2.0)
            & (u < w - 2.0)
            & (v_coord >= 2.0)
            & (v_coord < h - 2.0)
        )
        if not np.any(in_bounds):
            continue

        # Derinlik tamponu görünürlük testi
        z_buf, z_scale = rasterize_camera_depth(
            v64, f64, K, R, t, w, h, downsample=depth_downsample
        )
        dh, dw = z_buf.shape
        zu = np.clip(np.round(u[in_bounds] * z_scale).astype(np.int32), 0, dw - 1)
        zv = np.clip(np.round(v_coord[in_bounds] * z_scale).astype(np.int32), 0, dh - 1)
        z_vis = z_buf[zv, zu]
        visible_sub = z[in_bounds] <= (z_vis + depth_margin_m)

        vis_idx = np.nonzero(in_bounds)[0][visible_sub]
        if vis_idx.size == 0:
            continue

        colors = np.zeros((n_tex, 3), dtype=np.float32)
        weights = np.zeros(n_tex, dtype=np.float32)

        sampled = _bilinear_sample(rgb, u[vis_idx], v_coord[vis_idx])
        # Görüntü kenarına yaklaştıkça yumuşak azaltma
        margin_x = np.minimum(u[vis_idx], (w - 1.0) - u[vis_idx]) / max(1.0, 0.08 * w)
        margin_y = np.minimum(v_coord[vis_idx], (h - 1.0) - v_coord[vis_idx]) / max(1.0, 0.08 * h)
        border_w = np.clip(np.minimum(margin_x, margin_y), 0.0, 1.0)

        ang_w = np.power(np.clip(ndotv[vis_idx], 0.0, 1.0), 3.0)
        w_view = (ang_w * border_w * kind_boost.get(kind, 1.0)).astype(np.float32)

        colors[vis_idx] = sampled
        weights[vis_idx] = w_view
        per_view_samples.append((colors, weights, kind))

    if not per_view_samples:
        raise RuntimeError("Hiçbir kamera görünümünden geçerli UV dokusu örneklenemedi!")

    # Ön kameraya göre kanal bazlı hafif pozlama/renk dengeleme (dikiş azaltma)
    ref_idx = next((i for i, (_, _, k) in enumerate(per_view_samples) if k == "front"), 0)
    ref_c, ref_w, _ = per_view_samples[ref_idx]

    accum_c = np.zeros((n_tex, 3), dtype=np.float64)
    accum_w = np.zeros(n_tex, dtype=np.float64)

    for i, (c, w_v, _) in enumerate(per_view_samples):
        c_adj = c
        if i != ref_idx:
            overlap = (w_v > 0.15) & (ref_w > 0.15)
            if int(overlap.sum()) > 200:
                ref_mean = ref_c[overlap].mean(axis=0)
                cur_mean = np.maximum(c[overlap].mean(axis=0), 1.0)
                gain = np.clip(ref_mean / cur_mean, 0.80, 1.25).astype(np.float32)
                c_adj = np.clip(c * gain[None, :], 0.0, 255.0)
        accum_c += c_adj.astype(np.float64) * w_v[:, None].astype(np.float64)
        accum_w += w_v.astype(np.float64)

    has_color = accum_w > 1e-6
    tex_rgb = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    cov_mask = np.zeros((tex_size, tex_size), dtype=bool)

    out_vals = np.zeros((n_tex, 3), dtype=np.uint8)
    out_vals[has_color] = np.clip(
        accum_c[has_color] / accum_w[has_color, None], 0.0, 255.0
    ).astype(np.uint8)
    tex_rgb[valid_uv] = out_vals
    cov_mask[valid_uv] = has_color

    # Görülemeyen arka/kenar bölgeleri dikişsiz doldur
    filled = _push_pull_inpaint(tex_rgb, cov_mask)
    return filled, cov_mask
