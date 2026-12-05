"""Yedek kamera kestirici (`plan_b_pixel3dmm.md` §4.4).

Çekirdeğin kendi kamera dışa aktarımı bozulursa veya iç parametre yorumunda kayma
olursa: son FLAME mesh'i (5023 vertex) ve orijinal tam çözünürlüklü görüntüler
üzerinden MediaPipe 2D↔3D FLAME landmark eşlemesi + `cv2.solvePnP` ile OpenCV
kameraları doğrudan geri kazanılır. Kırpım hesabına hiç girmez.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core_b.camera_utils import estimate_intrinsics_from_exif, project_points_opencv
from core_b.contract import InputView


def evaluate_barycentric_landmarks(
    verts: np.ndarray,
    faces: np.ndarray,
    lmk_faces_idx: np.ndarray,
    lmk_bary_coords: np.ndarray,
) -> np.ndarray:
    """FLAME vertex dizisinden barisentrik koordinatlarla 3D landmark konumlarını hesaplar."""
    verts_arr = np.asarray(verts, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int64)
    f_idx = np.asarray(lmk_faces_idx, dtype=np.int64).reshape(-1)
    bary = np.asarray(lmk_bary_coords, dtype=np.float64).reshape(-1, 3)

    tri_verts = verts_arr[faces_arr[f_idx]]  # (L, 3, 3)
    return np.einsum("li,lij->lj", bary, tri_verts)


def solve_pnp_camera(
    points_3d: np.ndarray,
    points_2d: np.ndarray,
    width: int,
    height: int,
    *,
    K: Optional[np.ndarray] = None,
    exif_f35_mm: Optional[float] = None,
    use_ransac: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """2D↔3D eşleşmelerinden OpenCV dünya→kamera `(K, R, t)` ve medyan reprojection hatası döner."""
    import cv2

    pts3 = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
    pts2 = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    if pts3.shape[0] < 6 or pts3.shape[0] != pts2.shape[0]:
        raise ValueError(f"PnP için en az 6 eşleşmiş nokta gerekir, gelen: {pts3.shape[0]}")

    K_mat = (
        np.asarray(K, dtype=np.float64)
        if K is not None
        else estimate_intrinsics_from_exif(width, height, exif_f35_mm=exif_f35_mm)
    )
    dist = np.zeros((4, 1), dtype=np.float64)

    if use_ransac and pts3.shape[0] >= 8:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3,
            pts2,
            K_mat,
            dist,
            iterationsCount=200,
            reprojectionError=max(4.0, 0.008 * max(width, height)),
            confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 6:
            ok, rvec, tvec = cv2.solvePnP(pts3, pts2, K_mat, dist, flags=cv2.SOLVEPNP_EPNP)
            if not ok:
                raise RuntimeError("cv2.solvePnP başarısız oldu")
            inlier_idx = np.arange(pts3.shape[0])
        else:
            inlier_idx = inliers.reshape(-1)
    else:
        ok, rvec, tvec = cv2.solvePnP(pts3, pts2, K_mat, dist, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            raise RuntimeError("cv2.solvePnP başarısız oldu")
        inlier_idx = np.arange(pts3.shape[0])

    # İteratif LM ince ayarı
    ok_ref, rvec, tvec = cv2.solvePnP(
        pts3[inlier_idx],
        pts2[inlier_idx],
        K_mat,
        dist,
        rvec=rvec,
        tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok_ref:
        raise RuntimeError("cv2.solvePnP iteratif iyileştirme başarısız oldu")

    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3)

    # Kameranın önü pozitif z olmalı
    uv_pred, depths = project_points_opencv(pts3, K_mat, R, t)
    if np.median(depths) <= 0:
        raise RuntimeError("Çözülen kamerada yüz kameranın arkasında (z <= 0)")

    err_px = float(np.median(np.linalg.norm(uv_pred[inlier_idx] - pts2[inlier_idx], axis=1)))
    return K_mat, R, t, err_px


def load_mediapipe_embedding(embedding_path: Path | str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`mediapipe_landmark_embedding.npz` dosyasından `(lmk_faces_idx, lmk_bary_coords, mp_indices)` okur."""
    data = np.load(Path(embedding_path), allow_pickle=True)
    f_key = "lmk_face_idx" if "lmk_face_idx" in data else "lmk_faces_idx"
    b_key = "lmk_b_coords" if "lmk_b_coords" in data else "lmk_bary_coords"
    lmk_faces_idx = np.asarray(data[f_key], dtype=np.int64).reshape(-1)
    lmk_bary_coords = np.asarray(data[b_key], dtype=np.float64).reshape(-1, 3)
    if "landmark_indices" in data:
        mp_indices = np.asarray(data["landmark_indices"], dtype=np.int64).reshape(-1)
    elif "mp_indices" in data:
        mp_indices = np.asarray(data["mp_indices"], dtype=np.int64).reshape(-1)
    else:
        mp_indices = np.arange(len(lmk_faces_idx), dtype=np.int64)
    return lmk_faces_idx, lmk_bary_coords, mp_indices


def recover_cameras_for_views(
    verts: np.ndarray,
    faces: np.ndarray,
    views: Sequence[InputView],
    embedding_path: Path | str,
    face_landmarker_model: Path | str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Her girdi görüşü için MediaPipe + FLAME PnP ile kameraları geri kazanır."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    lmk_faces_idx, lmk_bary_coords, mp_indices = load_mediapipe_embedding(embedding_path)
    pts_3d = evaluate_barycentric_landmarks(verts, faces, lmk_faces_idx, lmk_bary_coords)

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_landmarker_model)),
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    cameras: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        for view in views:
            bgr = cv2.imread(str(view.path))
            if bgr is None:
                raise FileNotFoundError(f"Görüntü okunamadı: {view.path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect(mp_img)
            if not res.face_landmarks:
                warnings.append(
                    {
                        "code": "no_face",
                        "image": view.image,
                        "message_tr": f"{view.image} görüntüsünde yedek kamera için yüz bulunamadı.",
                    }
                )
                continue

            lms = res.face_landmarks[0]
            pts_2d = np.array(
                [[lms[int(idx)].x * view.width, lms[int(idx)].y * view.height] for idx in mp_indices],
                dtype=np.float64,
            )
            K, R, t, err_px = solve_pnp_camera(
                pts_3d,
                pts_2d,
                view.width,
                view.height,
                exif_f35_mm=view.exif_f35_mm,
            )
            cameras.append(
                {
                    "image": view.image,
                    "width": view.width,
                    "height": view.height,
                    "K": K.tolist(),
                    "R": R.tolist(),
                    "t": t.tolist(),
                    "kind": view.kind,
                    "_reproj_median_px": round(err_px, 2),
                }
            )
    return cameras, warnings
