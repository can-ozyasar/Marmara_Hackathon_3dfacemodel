"""Çoklu fotoğraftan görünürlük ağırlıklı UV doku pişirme — V4 "stüdyo" (`product/texture_bake.py`).

Yarışma A2 kuralı:
- Doku %100 kişinin KENDİ fotoğraflarından gelir (üretken/sentetik albedo YASAK).
  Görülmeyen bölgeler yalnızca kişinin kendi gözlenen piksellerinin 3D yüzey üzerinde
  harmonik (Laplace) yayılımıyla doldurulur.

V4 hattı:
1. Sabit FLAME UV atlasında her texel'in 3D konumu / normali.
2. Görüş başına derinlik testi + **siluet kenarı reddi** (5x5 min-filtreli derinlik): kulak
   arkası / saç kenarında arka plan veya kulak pikseli sızmaz (zikzak merdiven biter).
3. Yumuşak rampa ağırlıkları (sert %25 kesim yerine smoothstep) → renk lekesi geçişi yok.
4. **Mesh üzerinde düşük frekanslı kazanç alanı** ile görüşler arası renk/pozlama dengeleme
   (ön → 45° → 90° → video zinciri). Yüksek frekans (gözenek, kirpik, sakal) korunur.
5. Alt boyunda yaka/tişört (beyaz) ve ceket (koyu) pikselleri cilt referansına göre bastırılır.
6. Görülmeyen bölgeler (arka kafa, boyun altı) 5023 FLAME vertex grafında harmonik yayılımla
   doldurulur. UV dikişinin iki yakası AYNI 3D vertex'i paylaştığı için arka kafa/boyun dikiş
   çizgisi matematiksel olarak sıfır renk farkı verir.
7. UV adaları dışına dolgu (gutter) → WebGL mipmap/bilinear örneklemesi siyaha düşmez.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

from product.raster import build_or_load_uv_atlas_cache, rasterize_camera_depth


# ----------------------------------------------------------------------------------------------
# Temel yardımcılar
# ----------------------------------------------------------------------------------------------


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
    top = img[y0, x0] * (1.0 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1.0 - fx) + img[y1, x1] * fx
    return top * (1.0 - fy) + bot * fy


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float64) - e0) / max(e1 - e0, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _min_filter_2d(a: np.ndarray, radius: int) -> np.ndarray:
    """Saf numpy kare min-filtre (ayrılabilir)."""
    if radius <= 0:
        return a
    out = a
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        p = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        acc = np.take(p, np.arange(0, n), axis=axis)
        for k in range(1, 2 * radius + 1):
            acc = np.minimum(acc, np.take(p, np.arange(k, k + n), axis=axis))
        out = acc
    return out


def _erode_mask_2d(mask: np.ndarray, radius: int) -> np.ndarray:
    """Saf numpy 2D ikili maske aşındırması (ayrılabilir, min-filtre tabanlı)."""
    if radius <= 0:
        return mask
    return _min_filter_2d(mask.astype(np.float32), radius) > 0.5
def _box_blur(a: np.ndarray, radius: int) -> np.ndarray:
    """Integral görüntü ile hızlı kutu bulanıklığı (2D, float)."""
    if radius <= 0:
        return a.astype(np.float32)
    x = a.astype(np.float64)
    for axis in (0, 1):
        n = x.shape[axis]
        pad = [(0, 0)] * x.ndim
        pad[axis] = (radius + 1, radius)
        p = np.pad(x, pad, mode="edge")
        c = np.cumsum(p, axis=axis)
        hi = np.take(c, np.arange(2 * radius + 1, 2 * radius + 1 + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        x = (hi - lo) / float(2 * radius + 1)
    return x.astype(np.float32)


def _push_pull_inpaint(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Boş texel'leri (`mask == False`) çok ölçekli piramit yayılımıyla doldurur (gutter için)."""
    if np.all(mask):
        return rgb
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

    total_w = float(pyr_w[-1].sum())
    global_color = (
        pyr_c[-1].sum(axis=(0, 1)) / total_w
        if total_w > 1e-6
        else np.array([196.0, 162.0, 142.0], dtype=np.float32)
    )
    coarse = np.where(
        pyr_w[-1][:, :, None] > 1e-6,
        pyr_c[-1] / np.maximum(pyr_w[-1][:, :, None], 1e-6),
        global_color[None, None, :],
    )
    for lvl in range(len(pyr_c) - 2, -1, -1):
        th, tw = pyr_c[lvl].shape[:2]
        up = np.asarray(
            Image.fromarray(np.clip(coarse, 0, 255).astype(np.uint8)).resize(
                (tw, th), resample=Image.Resampling.BILINEAR
            ),
            dtype=np.float32,
        )
        wl = pyr_w[lvl]
        obs = np.where((wl > 1e-6)[:, :, None], pyr_c[lvl] / np.maximum(wl[:, :, None], 1e-6), up)
        alpha = np.clip(wl, 0.0, 1.0)[:, :, None]
        coarse = alpha * obs + (1.0 - alpha) * up
    out = np.clip(coarse, 0.0, 255.0)
    # Gözlenen texel'ler birebir korunur
    out = np.where(mask[:, :, None], rgb.astype(np.float32), out)
    return out.astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# Mesh grafı üzerinde harmonik yayılım
# ----------------------------------------------------------------------------------------------


class _MeshGraph:
    """5023-vertex FLAME kenar grafı (yönlü kenar listesi, bincount tabanlı hızlı ortalama)."""

    def __init__(self, faces: np.ndarray, n_verts: int) -> None:
        f = np.asarray(faces, dtype=np.int64)
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
        e = np.concatenate([e, e[:, ::-1]], axis=0)
        e = np.unique(e, axis=0)
        self.src = e[:, 0]
        self.dst = e[:, 1]
        self.n = int(n_verts)
        self.deg = np.maximum(np.bincount(self.src, minlength=self.n).astype(np.float64), 1.0)

    def neighbor_mean(self, x: np.ndarray, valid: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Her vertex için (geçerli) komşu ortalaması ve geçerli komşu sayısı."""
        if valid is None:
            wts = np.ones(self.dst.shape[0], dtype=np.float64)
        else:
            wts = valid[self.dst].astype(np.float64)
        cnt = np.bincount(self.src, weights=wts, minlength=self.n)
        out = np.zeros((self.n, x.shape[1]), dtype=np.float64)
        for c in range(x.shape[1]):
            out[:, c] = np.bincount(self.src, weights=wts * x[self.dst, c], minlength=self.n)
        out /= np.maximum(cnt, 1e-12)[:, None]
        return out, cnt

    def harmonic_fill(self, values: np.ndarray, known: np.ndarray, *, smooth_iters: int = 300) -> np.ndarray:
        """Bilinen vertex değerlerini sabit tutup bilinmeyenleri harmonik olarak doldurur."""
        x = np.asarray(values, dtype=np.float64).copy()
        known = np.asarray(known, dtype=bool)
        if not np.any(known):
            return x
        filled = known.copy()
        # 1) Cephe yayılımı (BFS benzeri) ile hızlı başlangıç
        for _ in range(self.n):
            if filled.all():
                break
            avg, cnt = self.neighbor_mean(x, filled)
            front = (~filled) & (cnt > 0)
            if not np.any(front):
                break
            x[front] = avg[front]
            filled |= front
        if not filled.all():
            # Hiç gözlem olmayan bağımsız bileşenler (örn. göz küresi) → bilinenlerin ortalaması
            x[~filled] = x[known].mean(axis=0)
        # 2) Jacobi harmonik yumuşatma (bilinenler sabit)
        free = ~known
        if np.any(free):
            for _ in range(int(smooth_iters)):
                avg, _ = self.neighbor_mean(x)
                x[free] = avg[free]
        return x

    def smooth(self, x: np.ndarray, iters: int, lam: float = 0.5) -> np.ndarray:
        y = np.asarray(x, dtype=np.float64).copy()
        for _ in range(int(iters)):
            avg, _ = self.neighbor_mean(y)
            y = (1.0 - lam) * y + lam * avg
        return y


def _splat_to_vertices(
    tri_vid: np.ndarray, bary: np.ndarray, values: np.ndarray, weights: np.ndarray, n_verts: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Texel değerlerini barisentrik ağırlıklarla vertex'lere toplar → (ortalama, toplam ağırlık)."""
    acc = np.zeros((n_verts, values.shape[1]), dtype=np.float64)
    wacc = np.zeros(n_verts, dtype=np.float64)
    for k in range(3):
        wk = bary[:, k] * weights
        vid = tri_vid[:, k]
        wacc += np.bincount(vid, weights=wk, minlength=n_verts)
        for c in range(values.shape[1]):
            acc[:, c] += np.bincount(vid, weights=wk * values[:, c], minlength=n_verts)
    mean = acc / np.maximum(wacc, 1e-12)[:, None]
    return mean, wacc


def _interp_from_vertices(tri_vid: np.ndarray, bary: np.ndarray, vvals: np.ndarray) -> np.ndarray:
    return (
        bary[:, 0:1] * vvals[tri_vid[:, 0]]
        + bary[:, 1:2] * vvals[tri_vid[:, 1]]
        + bary[:, 2:3] * vvals[tri_vid[:, 2]]
    )


# ----------------------------------------------------------------------------------------------
# Ana pişirme
# ----------------------------------------------------------------------------------------------

_KIND_BOOST = {
    "front": 5.0,
    "right45": 3.0,
    "left45": 3.0,
    "extra": 2.8,
    "right90": 2.2,
    "left90": 2.2,
    "video": 0.18,
}


def bake_multiview_texture(
    verts: np.ndarray,
    faces: np.ndarray,
    vt: np.ndarray,
    ft: np.ndarray,
    cameras: Sequence[Dict[str, Any]],
    inputs_dir: Path | str,
    *,
    tex_size: int = 2048,
    atlas_cache_path: Optional[Path | str] = None,
    depth_margin_m: float = 0.004,
    depth_downsample: int = 1,
    angle_power: float = 6.0,
    neck_soft_y: float = -0.110,
    neck_drop_y: float = -0.148,
    gutter_px: int = 12,
    feather_px: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Çoklu fotoğraflardan keskin, dikişsiz 2D UV doku (`(tex_size, tex_size, 3) uint8`) üretir.

    Döner: `(texture_rgb, observed_mask)`.
    """
    face_buf, bary_buf = build_or_load_uv_atlas_cache(vt, ft, tex_size=tex_size, cache_path=atlas_cache_path)
    valid_uv = face_buf >= 0
    f_idx = face_buf[valid_uv]
    b = bary_buf[valid_uv].astype(np.float64)  # (N, 3)

    v64 = np.asarray(verts, dtype=np.float64)
    f64 = np.asarray(faces, dtype=np.int64)
    n_verts = v64.shape[0]
    vn = compute_vertex_normals(v64, f64).astype(np.float64)
    graph = _MeshGraph(f64, n_verts)

    tri_vid = f64[f_idx]  # (N, 3)
    tex_pos = np.einsum("ni,nij->nj", b, v64[tri_vid])
    tex_nrm = np.einsum("ni,nij->nj", b, vn[tri_vid])
    tex_nrm /= np.maximum(np.linalg.norm(tex_nrm, axis=1, keepdims=True), 1e-12)
    vt64 = np.asarray(vt, dtype=np.float64)
    ft64 = np.asarray(ft, dtype=np.int64)
    tex_uv = np.einsum("ni,nij->nj", b, vt64[ft64[f_idx]])  # FLAME UV [0, 1]^2
    # FLAME UV atlasında sol/sağ göz küreleri üst köşe adalarındadır: yan açıların göz kapağı
    # derisini iris/sklera üzerine sızdırmasını engellemek için işaretlenir.
    is_eyeball_tex = (tex_uv[:, 1] > 0.835) & ((tex_uv[:, 0] < 0.15) | (tex_uv[:, 0] > 0.85))
    in_root = Path(inputs_dir)
    # 3D kamera merkezinden (+z kosinüsü) gerçek ön fotoğrafı otomatik tanı (zaman damgalı
    # 10 açılı çekimlerde dosya adına bağlı kalmadan en dik ön kareyi seçer!)
    front_cam_img: Optional[str] = None
    best_front_score = -1.0
    for c in cameras:
        if not (in_root / str(c["image"])).is_file():
            continue
        if str(c.get("kind", "video")) == "video":
            continue
        Rc = np.asarray(c["R"], dtype=np.float64)
        tc = np.asarray(c["t"], dtype=np.float64).reshape(3)
        cc = -Rc.T @ tc
        f_cos = float(cc[2] / max(np.linalg.norm(cc), 1e-9))
        v_pitch = abs(float(cc[1] / max(np.linalg.norm(cc), 1e-9)))
        # Göz hizasında tam karşıdan bakan ön fotoğrafı seç (yukarı/aşağı eğik çekimleri cezalandır)
        score = f_cos - 0.35 * v_pitch + (0.05 if str(c.get("kind", "")) == "front" else 0.0)
        if f_cos > 0.82 and score > best_front_score:
            best_front_score = score
            front_cam_img = str(c["image"])
    n_tex = tex_pos.shape[0]

    # ------------------------------------------------------------------ 1. Görüş başına örnekleme
    views: List[Dict[str, Any]] = []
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

        cam_center = -R.T @ t
        view_dir = cam_center[None, :] - tex_pos
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-12)
        ndotv = np.sum(tex_nrm * view_dir, axis=1)

        p_cam = tex_pos @ R.T + t[None, :]
        z = p_cam[:, 2]
        safe_z = np.where(z > 1e-6, z, 1e-6)
        uv = ((p_cam / safe_z[:, None]) @ K.T)[:, :2]
        u, v_coord = uv[:, 0], uv[:, 1]

        in_bounds = (
            (z > 0.05) & (ndotv > 0.15)
            & (u >= 2.0) & (u < w - 2.0) & (v_coord >= 2.0) & (v_coord < h - 2.0)
        )
        if not np.any(in_bounds):
            continue

        # Derinlik tamponu ~512 px ölçeğinde 4× hızlıdır; renk örnekleme yine tam çözünürlüklü fotoğraftan yapılır
        eff_down = max(int(depth_downsample), int(round(max(w, h) / 512.0)))
        z_buf, z_scale = rasterize_camera_depth(v64, f64, K, R, t, w, h, downsample=eff_down)
        # 1) İç oklüzyon kenarı (kulak/burun/çene önü): komşulukta çok daha yakın yüzey varsa reddet
        fg_mask = np.isfinite(z_buf)
        z_buf_f = np.where(fg_mask, z_buf, 1e9)
        z_min = _min_filter_2d(z_buf_f, 2)
        # 2) Dış siluet duvar koruması: arka plan duvarına (`~fg_mask`) çok yakın piksellerde
        #    çene altı / burun kanadı / kulak kenarına beyaz duvar sızmasını tamamen engelle!
        sil_hard = _erode_mask_2d(fg_mask, 2)
        sil_soft = _box_blur(sil_hard.astype(np.float32), 2)
        dh, dw = z_buf.shape
        ib = np.nonzero(in_bounds)[0]
        zu = np.clip(np.round(u[ib] * z_scale).astype(np.int32), 0, dw - 1)
        zv = np.clip(np.round(v_coord[ib] * z_scale).astype(np.int32), 0, dh - 1)
        zi = z[ib]
        vis = (
            sil_hard[zv, zu]
            & (zi <= z_buf_f[zv, zu] + depth_margin_m)
            & (zi <= z_min[zv, zu] + 2.5 * depth_margin_m)
        )
        vis_idx = ib[vis]
        if vis_idx.size == 0:
            continue

        sampled = _bilinear_sample(rgb, u[vis_idx], v_coord[vis_idx]).astype(np.float32)
        margin_x = np.minimum(u[vis_idx], (w - 1.0) - u[vis_idx]) / max(1.0, 0.08 * w)
        margin_y = np.minimum(v_coord[vis_idx], (h - 1.0) - v_coord[vis_idx]) / max(1.0, 0.08 * h)
        border_w = np.clip(np.minimum(margin_x, margin_y), 0.0, 1.0)
        sil_w = _smoothstep(0.35, 0.95, sil_soft[zv[vis], zu[vis]])
        # Yumuşak açı tabanı: 0.18..0.38 arası grazing bölgede ağırlık sıfıra iner (duvar/kenar halesi yok)
        nd = np.clip(ndotv[vis_idx], 0.0, 1.0)
        ang_w = np.power(nd, float(angle_power)) * _smoothstep(0.18, 0.38, nd)
        is_ba = bool(cam.get("ba_refined", True))
        # Kamera kafa arkasından bakıyorsa (z_cam_center < -0.02 * r) veya BA'dan düştüyse
        # yalnızca arka saç bölgesinde (`z < -0.045`) aktif kalsın; kulak/şakak/yüzde çift kulak yapmasın!
        cam_z_cos = float(cam_center[2] / max(np.linalg.norm(cam_center), 1e-9))
        is_rear_cam = cam_z_cos < -0.05
        if is_ba and not is_rear_cam:
            ba_mult = np.ones(vis_idx.shape[0], dtype=np.float64)
        else:
            z_vis = tex_pos[vis_idx, 2]
            ba_mult = 0.02 + 0.43 * (1.0 - _smoothstep(-0.050, -0.025, z_vis))
        is_true_front = front_cam_img is not None and str(cam["image"]) == front_cam_img
        eff_kind = "front" if is_true_front else kind
        w_view = (ang_w * border_w * sil_w * _KIND_BOOST.get(eff_kind, 1.0) * ba_mult).astype(np.float64)
        # Kulak bölgesinde (|x| > 65 mm) düz ön kamera arka duvarı taşırır; yan açıları öne çıkar
        ear_sub = (
            (np.abs(tex_pos[vis_idx, 0]) > 0.065)
            & (tex_pos[vis_idx, 1] > -0.055)
            & (tex_pos[vis_idx, 1] < 0.035)
            & (tex_pos[vis_idx, 2] > -0.055)
            & (tex_pos[vis_idx, 2] < 0.015)
        )
        if np.any(ear_sub):
            lat_cos = np.abs(view_dir[vis_idx[ear_sub], 0])
            w_view[ear_sub] *= 0.12 + 0.88 * _smoothstep(0.25, 0.55, lat_cos)
        if front_cam_img is not None and not is_true_front:
            eb_sub = is_eyeball_tex[vis_idx]
            if np.any(eb_sub):
                w_view[eb_sub] *= 0.015

        views.append({"idx": vis_idx, "col": sampled, "w": w_view, "kind": eff_kind})

    if not views:
        raise RuntimeError("Hiçbir kamera görünümünden geçerli UV dokusu örneklenemedi!")

    # ------------------------------------------------------------------ 2. Yaka / giysi bastırma
    y_tex = tex_pos[:, 1]
    ref_view = next((vw for vw in views if vw["kind"] == "front"), max(views, key=lambda q: q["w"].sum()))
    ri = ref_view["idx"]
    cheek = (
        (y_tex[ri] > -0.06) & (y_tex[ri] < 0.0) & (np.abs(tex_pos[ri, 0]) > 0.025)
        & (np.abs(tex_pos[ri, 0]) < 0.06) & (ref_view["w"] > 0.05 * ref_view["w"].max())
    )
    skin_ref = (
        np.median(ref_view["col"][cheek], axis=0) if int(cheek.sum()) > 50 else np.array([190.0, 150.0, 128.0])
    )
    skin_lum = float(skin_ref.mean())
    skin_chroma = float((skin_ref[0] - skin_ref[2]) / max(skin_lum, 1.0))

    for vw in views:
        ii = vw["idx"]
        yy = y_tex[ii]
        ny = tex_nrm[ii, 1]
        low = yy < neck_soft_y
        # Çene altı (aşağı bakan submental bölge) ve kulak kenarı beyaz duvar parlamasını temizle
        under_chin = (yy < -0.075) & (ny < -0.35) & (~low)
        ear_rim = (
            (np.abs(tex_pos[ii, 0]) > 0.065)
            & (yy > -0.055)
            & (yy < 0.035)
            & (tex_pos[ii, 2] > -0.055)
            & (tex_pos[ii, 2] < 0.015)
        )
        white_guard = under_chin | ear_rim
        if not np.any(low) and not np.any(white_guard):
            continue
        w_new = vw["w"].copy()
        if np.any(low):
            c = vw["col"][low].astype(np.float64)
            lum = c.mean(axis=1)
            chroma = (c[:, 0] - c[:, 2]) / np.maximum(lum, 1.0)
            dl = np.abs(lum - skin_lum) / max(skin_lum, 1.0)
            dc = np.maximum(0.0, skin_chroma - chroma)
            skin_like = np.exp(-((dl / 0.35) ** 2)) * np.exp(-((dc / 0.12) ** 2))
            drop = yy[low] < neck_drop_y
            factor = skin_like
            factor[drop] = 0.0
            w_new[low] *= factor
        if np.any(white_guard):
            c_uc = vw["col"][white_guard].astype(np.float64)
            lum_uc = c_uc.mean(axis=1)
            chr_uc = (c_uc[:, 0] - c_uc[:, 2]) / np.maximum(lum_uc, 1.0)
            white_cloth = (lum_uc > skin_lum + 35.0) & (chr_uc < 0.06)
            if np.any(white_cloth):
                sub = w_new[white_guard]
                sub[white_cloth] = 0.0
                w_new[white_guard] = sub
        vw["w"] = w_new

    # ------------------------------------------------------------------ 3. Yumuşak rampa ağırlıkları
    max_w = np.zeros(n_tex, dtype=np.float64)
    for vw in views:  # idx bir görüş içinde benzersiz
        max_w[vw["idx"]] = np.maximum(max_w[vw["idx"]], vw["w"])
    for vw in views:
        rel = vw["w"] / np.maximum(max_w[vw["idx"]], 1e-12)
        vw["w_clean"] = vw["w"] * _smoothstep(0.12, 0.45, rel)

    # ------------------------------------------------------------------ 4. Görüşler arası kazanç alanı
    # Öncelik sırası: ön → 45° → 90° → video. Her görüş, şimdiye kadar birleştirilmiş kompozite
    # mesh üzerinde düşük frekanslı (vertex çözünürlüğünde, yumuşatılmış) kanal kazancıyla eşlenir.
    order = sorted(range(len(views)), key=lambda i: -_KIND_BOOST.get(views[i]["kind"], 1.0))
    comp_acc = np.zeros((n_verts, 3), dtype=np.float64)
    comp_w = np.zeros(n_verts, dtype=np.float64)
    for rank, i in enumerate(order):
        vw = views[i]
        tv = tri_vid[vw["idx"]]
        bb = b[vw["idx"]]
        step = 4 if tv.shape[0] > 200_000 else 1
        v_mean, v_w = _splat_to_vertices(
            tv[::step], bb[::step], vw["col"][::step].astype(np.float64), vw["w"][::step], n_verts
        )
        if rank > 0 and comp_w.max() > 0:
            comp_mean = comp_acc / np.maximum(comp_w, 1e-12)[:, None]
            ov = (v_w > 0.03 * v_w.max()) & (comp_w > 0.03 * comp_w.max())
            if int(ov.sum()) >= 30:
                ratio = np.ones((n_verts, 3), dtype=np.float64)
                ratio[ov] = np.clip(comp_mean[ov] / np.maximum(v_mean[ov], 1.0), 0.6, 1.6)
                # log-uzayında yay + yumuşat (düşük frekans kazanç alanı)
                lg = np.log(ratio)
                lg = graph.harmonic_fill(lg, ov, smooth_iters=80)
                lg = graph.smooth(lg, iters=25)
                # Genel kazancı ve uç değerleri sınırla
                lg = np.clip(lg, np.log(0.72), np.log(1.38))
                gain_tex = np.exp(_interp_from_vertices(tv, bb, lg)).astype(np.float32)
                vw["col"] = np.clip(vw["col"] * gain_tex, 0.0, 255.0)
                v_mean, v_w = _splat_to_vertices(
                    tv[::step], bb[::step], vw["col"][::step].astype(np.float64), vw["w"][::step], n_verts
                )
        comp_acc += v_mean * v_w[:, None]
        comp_w += v_w

    # ------------------------------------------------------------------ 5. Kompozit
    accum_c = np.zeros((n_tex, 3), dtype=np.float64)
    accum_w = np.zeros(n_tex, dtype=np.float64)
    for vw in views:
        wc = vw["w_clean"]
        ii = vw["idx"]
        accum_w[ii] += wc
        for c in range(3):
            accum_c[ii, c] += vw["col"][:, c].astype(np.float64) * wc
    has_color = accum_w > 1e-6
    obs_vals = np.zeros((n_tex, 3), dtype=np.float64)
    obs_vals[has_color] = accum_c[has_color] / accum_w[has_color, None]

    # ------------------------------------------------------------------ 6. 3D harmonik dolgu
    hstep = 2 if n_tex > 400_000 else 1
    vcol, vw_obs = _splat_to_vertices(
        tri_vid[::hstep], b[::hstep], obs_vals[::hstep], has_color[::hstep].astype(np.float64), n_verts
    )
    # Sınırdaki gerçek cilt piksellerini hemen yakala (`0.25`) ki boyun/kulak geçişinde ton farkı olmasın
    _, v_tot = _splat_to_vertices(
        tri_vid[::hstep], b[::hstep], obs_vals[::hstep], np.ones(tri_vid[::hstep].shape[0]), n_verts
    )
    v_known = vw_obs > 0.25 * np.maximum(v_tot, 1e-12)
    vcol_filled = graph.harmonic_fill(vcol, v_known, smooth_iters=180)
    diffused = _interp_from_vertices(tri_vid, b, vcol_filled)

    # Gözlenen ↔ doldurulan sınırında geniş 3-geçişli Gaussian tüy (boyun/kulak arkası geçişi görünmez!)
    cov_img = np.zeros((tex_size, tex_size), dtype=np.float32)
    cov_img[valid_uv] = has_color.astype(np.float32)
    f_r = max(2, int(round(feather_px * (tex_size / 2048.0) / 3.0)))
    blurred = _box_blur(_box_blur(_box_blur(cov_img, f_r), f_r), f_r)
    alpha = _smoothstep(0.50, 0.99, blurred[valid_uv]) * has_color
    final_vals = alpha[:, None] * obs_vals + (1.0 - alpha[:, None]) * diffused

    # Alt görünüm (A4): görülemeyen derin burun deliği içine KESKİN SINIRSIZ yumuşak anatomik gölge
    ax = np.abs(tex_pos[:, 0])
    w_cav = (
        (1.0 - _smoothstep(0.0, 0.45, alpha))
        * (1.0 - _smoothstep(-0.78, -0.20, tex_nrm[:, 1]))
        * _smoothstep(0.002, 0.006, ax)
        * (1.0 - _smoothstep(0.015, 0.022, ax))
        * _smoothstep(-0.038, -0.028, tex_pos[:, 1])
        * (1.0 - _smoothstep(-0.014, -0.006, tex_pos[:, 1]))
        * _smoothstep(0.044, 0.056, tex_pos[:, 2])
    )
    if np.any(w_cav > 1e-4):
        final_vals *= (1.0 - 0.34 * w_cav)[:, None]

    tex = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    tex[valid_uv] = np.clip(final_vals, 0.0, 255.0).astype(np.uint8)

    # ------------------------------------------------------------------ 7. Netlik + gutter
    sharp = np.asarray(
        Image.fromarray(tex).filter(ImageFilter.UnsharpMask(radius=1.2, percent=45, threshold=2)), dtype=np.uint8
    )
    obs_img = np.zeros((tex_size, tex_size), dtype=bool)
    obs_img[valid_uv] = alpha > 0.5
    tex = np.where(obs_img[:, :, None], sharp, tex)
    # UV adaları dışını kenar renkleriyle doldur (mipmap/bilinear siyah sızıntısı yok)
    if gutter_px > 0:
        tex = _push_pull_inpaint(tex, valid_uv)

    cov_mask = np.zeros((tex_size, tex_size), dtype=bool)
    cov_mask[valid_uv] = has_color
    return tex, cov_mask
