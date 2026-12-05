"""Plan B kamera dönüşüm, kırpım ve benzerlik (Umeyama) matematiği.

Konvansiyonlar (ortak_sozlesme.md & plan_b_pixel3dmm.md §4.4):
- Mesh uzayı: FLAME kanonik (x sağ, y yukarı, z öne), METRE.
- Kamera uzayı: OpenCV dünya→kamera (x sağ, y aşağı, z ileri):
      x_cam = R @ X_world + t
      u = fx * (x_cam[0] / x_cam[2]) + cx
      v = fy * (x_cam[1] / x_cam[2]) + cy
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class SquareCropBox:
    """Orijinal görüntü üzerinde baş merkezli kare kırpım kutusu.

    `(x0, y0)` sol-üst köşe (orijinal piksel uzayında; kenar taşarsa negatif olabilir,
    bu durumda kırpımda sıfır/kenar dolgusu uygulanır), `side` kırpılan karenin kenar
    uzunluğu (orijinal piksel cinsinden).
    """

    x0: float
    y0: float
    side: float


def compute_head_crop_box(
    bbox_xyxy: Tuple[float, float, float, float],
    img_width: int,
    img_height: int,
    scale_factor: float = 2.0,
) -> SquareCropBox:
    """Yüz sınırlayıcı kutusundan (x1, y1, x2, y2) baş merkezli kare kırpım hesaplar.

    VGGTFace'in varsayılan ortadan kare kırpımında yüz çok küçük kalabildiği için
    kafa merkezli kare kırpım (`plan_b_pixel3dmm.md` §4.2) kullanılır.
    """
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    side = max(bw, bh) * float(scale_factor)
    # Kutu orijinal görüntüyü aşmasın diye üst sınırı görüntü uzun kenarına çek
    max_side = float(max(img_width, img_height))
    side = min(side, max_side)

    x0 = cx - 0.5 * side
    y0 = cy - 0.5 * side

    # Mümkünse görüntü sınırları içinde tut (kırpım kenardan taşmıyorsa kaydır)
    if side <= img_width:
        x0 = float(np.clip(x0, 0.0, img_width - side))
    if side <= img_height:
        y0 = float(np.clip(y0, 0.0, img_height - side))

    return SquareCropBox(x0=float(x0), y0=float(y0), side=float(side))


def crop_and_resize_image(
    image: np.ndarray,
    crop_box: SquareCropBox,
    target_size: int,
) -> np.ndarray:
    """Kare kırpım kutusunu uygular ve `target_size x target_size` boyutuna ölçekler.

    Sınır dışına taşan pikseller siyah (0) ile doldurulur; `(x0, y0, side)` koordinatları
    birebir korunur ki `uncrop_intrinsics` piksel altı hassasiyette geri dönebilsin.
    """
    from PIL import Image

    h, w = image.shape[:2]
    x0_i = int(round(crop_box.x0))
    y0_i = int(round(crop_box.y0))
    side_i = max(1, int(round(crop_box.side)))

    channels = image.shape[2] if image.ndim == 3 else 1
    canvas = (
        np.zeros((side_i, side_i, channels), dtype=image.dtype)
        if image.ndim == 3
        else np.zeros((side_i, side_i), dtype=image.dtype)
    )

    src_x1 = max(0, x0_i)
    src_y1 = max(0, y0_i)
    src_x2 = min(w, x0_i + side_i)
    src_y2 = min(h, y0_i + side_i)

    dst_x1 = src_x1 - x0_i
    dst_y1 = src_y1 - y0_i
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]

    pil_im = Image.fromarray(canvas)
    resized = pil_im.resize((target_size, target_size), resample=Image.Resampling.LANCZOS)
    return np.asarray(resized)


def uncrop_intrinsics(
    K_crop: np.ndarray,
    crop_box: SquareCropBox,
    target_size: int,
) -> np.ndarray:
    """Adım 1: Kırpılmış/ölçeklenmiş iç kamera matrisini orijinal çözünürlüğe çevirir.

    `s = target_size / crop_box.side` olmak üzere:
        fx = fx_c / s,   fy = fy_c / s
        cx = cx_c / s + x0,   cy = cy_c / s + y0
    """
    K_c = np.asarray(K_crop, dtype=np.float64)
    if K_c.shape != (3, 3):
        raise ValueError(f"K_crop (3,3) olmalı, gelen: {K_c.shape}")
    if crop_box.side <= 0 or target_size <= 0:
        raise ValueError("crop_box.side ve target_size pozitif olmalı")

    s = float(target_size) / float(crop_box.side)
    K_orig = np.array(
        [
            [K_c[0, 0] / s, K_c[0, 1] / s, K_c[0, 2] / s + crop_box.x0],
            [0.0, K_c[1, 1] / s, K_c[1, 2] / s + crop_box.y0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K_orig


def transform_camera_similarity(
    R: np.ndarray,
    t: np.ndarray,
    sigma: float,
    Q: np.ndarray,
    T: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Adım 2: Mesh'e uygulanan `X_flame = sigma * Q @ X + T` benzerlik dönüşümünü kameraya aktarır.

    OpenCV dünya→kamera (R, t) için izdüşüm değişmezliği:
        R' = R @ Q.T
        t' = sigma * t - R @ Q.T @ T
    """
    R_arr = np.asarray(R, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64).reshape(3)
    Q_arr = np.asarray(Q, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64).reshape(3)
    sigma_f = float(sigma)

    if sigma_f <= 0.0:
        raise ValueError(f"Benzerlik ölçeği sigma pozitif olmalı, gelen: {sigma_f}")
    if R_arr.shape != (3, 3) or Q_arr.shape != (3, 3):
        raise ValueError("R ve Q (3,3) olmalı")

    R_new = R_arr @ Q_arr.T
    t_new = sigma_f * t_arr - R_new @ T_arr
    return R_new, t_new


def fit_similarity_umeyama(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray | None = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Umeyama kapalı-form benzerlik dönüşümü: `dst ≈ sigma * (src @ Q.T) + T`.

    Yansımayı engeller (`det(Q) = +1`). `src` ve `dst`: `(N, 3)`.
    """
    X = np.asarray(src, dtype=np.float64)
    Y = np.asarray(dst, dtype=np.float64)
    if X.shape != Y.shape or X.ndim != 2 or X.shape[1] != 3 or X.shape[0] < 3:
        raise ValueError(f"Geçersiz nokta boyutları: src={X.shape}, dst={Y.shape}")

    if weights is None:
        w = np.full(X.shape[0], 1.0 / X.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != X.shape[0] or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("Geçersiz ağırlık vektörü")
        w = w / w.sum()

    mu_x = (w[:, None] * X).sum(axis=0)
    mu_y = (w[:, None] * Y).sum(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y

    var_x = float((w * np.sum(Xc * Xc, axis=1)).sum())
    if var_x <= 1e-15:
        raise ValueError("Kaynak noktalar dejenere (varyans ≈ 0)")

    cov = (Yc * w[:, None]).T @ Xc  # (3, 3)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    Q = U @ S @ Vt
    sigma = float(np.trace(np.diag(D) @ S) / var_x)
    T = mu_y - sigma * (Q @ mu_x)
    return sigma, Q, T


def apply_similarity(points: np.ndarray, sigma: float, Q: np.ndarray, T: np.ndarray) -> np.ndarray:
    """`points`: (N, 3) → `sigma * points @ Q.T + T`."""
    pts = np.asarray(points, dtype=np.float64)
    return float(sigma) * (pts @ np.asarray(Q, dtype=np.float64).T) + np.asarray(
        T, dtype=np.float64
    ).reshape(1, 3)


def project_points_opencv(
    points_3d: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """3D noktaları OpenCV kamerasıyla 2D piksellere izdüşürür.

    Dönüş:
        uv: (N, 2) piksel koordinatları
        depths: (N,) kamera z derinlikleri (>0 kamera önünde)
    """
    pts = np.asarray(points_3d, dtype=np.float64)
    K_arr = np.asarray(K, dtype=np.float64)
    R_arr = np.asarray(R, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64).reshape(1, 3)

    cam = pts @ R_arr.T + t_arr
    depths = cam[:, 2]
    safe_z = np.where(np.abs(depths) > 1e-9, depths, np.where(depths >= 0, 1e-9, -1e-9))
    norm = cam / safe_z[:, None]
    proj = norm @ K_arr.T
    return proj[:, :2], depths


def estimate_intrinsics_from_exif(
    width: int,
    height: int,
    exif_f35_mm: float | None = None,
    default_f35_mm: float = 26.0,
) -> np.ndarray:
    """EXIF 35 mm eşdeğer odak uzaklığından iç kamera matrisi üretir (ortak_sozlesme.md adım 3)."""
    f35 = float(exif_f35_mm) if (exif_f35_mm is not None and exif_f35_mm > 0) else float(default_f35_mm)
    f_px = (f35 / 36.0) * float(max(width, height))
    return np.array(
        [
            [f_px, 0.0, 0.5 * width],
            [0.0, f_px, 0.5 * height],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def align_and_match_ba_cameras(
    orig_exts: np.ndarray,
    orig_ints: np.ndarray,
    ba_exts: np.ndarray,
    ba_ints: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BA sonrası kameraları orijinal görüş indekslerine eşler ve düşen görüşleri BA uzayına hizalar.

    VGGTFace BA öncesinde düşük iz sayısına sahip profil görüşlerini (`drop view before BA`)
    çıkarabilir ve Pycolmap sahne ölçeğini/konumunu değiştirebilir. Bu fonksiyon:
    1. Her BA kamerasını `SO(3)` dönme yakınlığıyla (`trace(R_ba @ R_orig^T)`) gerçek görüşüne eşler.
    2. Eşleşen kameraların 3D merkez + eksen uçlarından Umeyama benzerliği `(s_ba, Q_ba, T_ba)` çözer.
    3. BA dışı kalan görüşlerin ön-BA kameralarını bu benzerlikle tam BA uzayına taşır.

    Dönüş: `(full_exts (N,3,4), full_ints (N,3,3), ba_refined (N,) bool)`
    """
    orig_e = np.asarray(orig_exts, dtype=np.float64)
    orig_k = np.asarray(orig_ints, dtype=np.float64)
    ba_e = np.asarray(ba_exts, dtype=np.float64)
    ba_k = np.asarray(ba_ints, dtype=np.float64)
    n_orig = orig_e.shape[0]
    n_ba = ba_e.shape[0]

    # N == M ise birebir eşleşme (düşen görüş yok)
    ba_matched: dict[int, int] = {}
    if n_ba == n_orig:
        for i in range(n_orig):
            ba_matched[i] = i
    else:
        used_orig: set[int] = set()
        for k in range(n_ba):
            R_ba = ba_e[k, :3, :3]
            best_i, best_score = -1, -1e9
            for i in range(n_orig):
                if i in used_orig:
                    continue
                R_o = orig_e[i, :3, :3]
                rot_sim = float(np.trace(R_ba @ R_o.T))
                t_dist = float(np.linalg.norm(ba_e[k, :3, 3] - orig_e[i, :3, 3]))
                score = rot_sim - 0.05 * t_dist
                if score > best_score:
                    best_score = score
                    best_i = i
            if best_i >= 0 and best_score > 1.8:
                ba_matched[best_i] = k
                used_orig.add(best_i)

    # Eşleşen kameralardan kesin ön-BA -> son-BA 3D benzerlik dönüşümü:
    # R_b = R_o @ Q.T => Q = R_b.T @ R_o ve kamera merkezleri için c_b = s * (Q @ c_o) + T
    s_ba, Q_ba, T_ba = 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if len(ba_matched) >= 1 and len(ba_matched) < n_orig:
        M = np.zeros((3, 3), dtype=np.float64)
        c_src = []
        c_dst = []
        for i_orig, k_ba in sorted(ba_matched.items()):
            R_o, t_o = orig_e[i_orig, :3, :3], orig_e[i_orig, :3, 3]
            R_b, t_b = ba_e[k_ba, :3, :3], ba_e[k_ba, :3, 3]
            M += R_b.T @ R_o
            c_src.append(-R_o.T @ t_o)
            c_dst.append(-R_b.T @ t_b)
        U, _, Vt = np.linalg.svd(M)
        S_det = np.eye(3, dtype=np.float64)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            S_det[2, 2] = -1.0
        Q_ba = U @ S_det @ Vt

        u_pts = np.asarray(c_src, dtype=np.float64) @ Q_ba.T
        v_pts = np.asarray(c_dst, dtype=np.float64)
        u_mean = u_pts.mean(axis=0)
        v_mean = v_pts.mean(axis=0)
        du = u_pts - u_mean
        dv = v_pts - v_mean
        denom = float(np.sum(du * du))
        if len(ba_matched) >= 2 and denom > 1e-12:
            s_cand = float(np.sum(du * dv) / denom)
            if s_cand > 1e-4:
                s_ba = s_cand
        T_ba = v_mean - s_ba * u_mean

    full_e = np.zeros((n_orig, 3, 4), dtype=np.float64)
    full_k = np.zeros((n_orig, 3, 3), dtype=np.float64)
    refined = np.zeros(n_orig, dtype=bool)

    for i in range(n_orig):
        if i in ba_matched:
            k = ba_matched[i]
            full_e[i] = ba_e[k, :3, :4]
            full_k[i] = ba_k[k, :3, :3]
            refined[i] = True
        else:
            R_aligned, t_aligned = transform_camera_similarity(
                orig_e[i, :3, :3], orig_e[i, :3, 3], s_ba, Q_ba, T_ba
            )
            full_e[i, :3, :3] = R_aligned
            full_e[i, :3, 3] = t_aligned
            full_k[i] = orig_k[i, :3, :3]
            refined[i] = False

    return full_e, full_k, refined
