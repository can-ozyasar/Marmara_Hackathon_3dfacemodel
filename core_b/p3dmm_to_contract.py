"""B-P (Pixel3DMM) çıktısını ortak sözleşmeye (`mesh.npz`, `cameras.json`, `meta.json`) çevirir.

Referans (`plan_b_pixel3dmm.md` §4.1, §4.4):
- Pixel3DMM `{PIXEL3DMM_TRACKING_OUTPUT}/{video_name}_nV.../` altına yazar:
  - `checkpoint/{kare:05d}.frame`: `torch.save` sözlüğü (`flame`: shape/exp/R/t, `camera`: R_base_*/t_base_*/fl/pp)
  - `mesh/canonical.ply` ve `mesh/{kare:05d}.ply` (`save_meshes=True` ile)
- `FLAME2023_no_jaw` ve `FLAME 2023 Open` 0.0000 mm farkla birebir aynı 5023-vertex topolojisindedir.
- Kamera dönüşümü doğrulamadan geçmezse otomatik olarak `recover_cameras_for_views` (PnP) yedeğine düşer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core_b.camera_utils import (
    SquareCropBox,
    project_points_opencv,
    uncrop_intrinsics,
)
from core_b.contract import EXPECTED_NUM_VERTS, InputView, load_inputs_manifest, save_core_outputs
from product.flame_io import FlameModel


def find_latest_tracking_dir(tracking_root: Path | str, video_name: str) -> Path:
    """`{video_name}_nV...` desenli en güncel Pixel3DMM çıktı klasörünü bulur."""
    root = Path(tracking_root)
    matches = sorted(
        (p for p in root.iterdir() if p.is_dir() and p.name.startswith(video_name)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not matches:
        raise FileNotFoundError(f"Pixel3DMM çıktı klasörü bulunamadı: {root}/{video_name}*")
    return matches[0]


def _load_ply_verts(ply_path: Path) -> np.ndarray:
    """ASCII veya binary PLY dosyasından vertex dizisini okur."""
    import trimesh

    mesh = trimesh.load(str(ply_path), process=False)
    return np.asarray(mesh.vertices, dtype=np.float32)


def _to_numpy(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    return np.asarray(val, dtype=np.float64)


def _extract_camera_from_frame(
    frame_data: Dict[str, Any],
    view: InputView,
    crop_box: Optional[SquareCropBox] = None,
    crop_size: int = 512,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pixel3DMM `.frame` sözlüğünden OpenCV tam çözünürlük `(K, R, t)` çıkarır."""
    cam = frame_data.get("camera")
    if not isinstance(cam, dict):
        return None

    # R_base_* ve t_base_* anahtarlarını bul
    r_key = next((k for k in cam if k.startswith("R_base") or k == "R"), None)
    t_key = next((k for k in cam if k.startswith("t_base") or k == "t"), None)
    if r_key is None or t_key is None:
        return None

    R = _to_numpy(cam[r_key]).reshape(3, 3)
    t = _to_numpy(cam[t_key]).reshape(3)

    # Odak uzaklığı (fl) ve optik merkez (pp) birimini kontrol et (normalize mi piksel mi?)
    fl = _to_numpy(cam.get("fl", [1.0])).reshape(-1)
    pp = _to_numpy(cam.get("pp", [0.0, 0.0])).reshape(-1)

    if fl.size == 1:
        fx_raw = fy_raw = float(fl[0])
    else:
        fx_raw, fy_raw = float(fl[0]), float(fl[1])

    # Normalize odak genelde ~[0.5, 10.0], piksel odak > 50
    if fx_raw < 30.0:
        fx_c = fx_raw * (crop_size / 2.0)
        fy_c = fy_raw * (crop_size / 2.0)
    else:
        fx_c, fy_c = fx_raw, fy_raw

    if abs(pp[0]) <= 2.0 and abs(pp[1]) <= 2.0:
        cx_c = (pp[0] + 1.0) * (crop_size / 2.0)
        cy_c = (pp[1] + 1.0) * (crop_size / 2.0)
    else:
        cx_c, cy_c = float(pp[0]), float(pp[1])

    K_crop = np.array(
        [[fx_c, 0.0, cx_c], [0.0, fy_c, cy_c], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    if crop_box is None:
        # Pixel3DMM varsayılan merkez kare kırpımı
        side = float(min(view.width, view.height))
        crop_box = SquareCropBox(
            x0=0.5 * (view.width - side),
            y0=0.5 * (view.height - side),
            side=side,
        )

    K_orig = uncrop_intrinsics(K_crop, crop_box, target_size=crop_size)
    return K_orig, R, t


def convert_p3dmm_to_contract(
    inputs_dir: Path | str,
    tracking_dir: Path | str,
    core_dir: Path | str,
    flame_dir: Path | str,
    *,
    timings_s: Optional[Dict[str, float]] = None,
    crop_boxes: Optional[Dict[str, SquareCropBox]] = None,
    face_landmarker_model: Optional[Path | str] = None,
    version: str = "0.1.0",
) -> Path:
    """Pixel3DMM çıktı klasörünü doğrulanmış ortak sözleşmeye dönüştürür."""
    import torch

    views = load_inputs_manifest(inputs_dir)
    flame = FlameModel.from_assets(flame_dir)
    tdir = Path(tracking_dir)
    ckpt_dir = tdir / "checkpoint"
    mesh_dir = tdir / "mesh"
    warnings: List[Dict[str, Any]] = []

    # 1. Kanonik FLAME 5023-vertex mesh'ini çıkar
    canonical_ply = mesh_dir / "canonical.ply"
    frame0_path = ckpt_dir / "00000.frame"
    verts: Optional[np.ndarray] = None

    if canonical_ply.is_file():
        v_ply = _load_ply_verts(canonical_ply)
        if v_ply.shape == (EXPECTED_NUM_VERTS, 3):
            verts = v_ply

    if verts is None and frame0_path.is_file():
        f0 = torch.load(str(frame0_path), map_location="cpu", weights_only=False)
        flame_dict = f0.get("flame", {})
        if "shape" in flame_dict:
            betas = _to_numpy(flame_dict["shape"]).reshape(-1)
            verts = flame.forward(betas=betas)

    if verts is None:
        raise FileNotFoundError(
            f"Pixel3DMM kanonik mesh veya 00000.frame bulunamadı: {tdir}"
        )

    # 2. Kameraları çıkar ve izdüşüm tutarlılığını doğrula
    cameras: List[Dict[str, Any]] = []
    cam_ok = True
    for i, view in enumerate(views):
        fpath = ckpt_dir / f"{i:05d}.frame"
        if not fpath.is_file():
            cam_ok = False
            break
        fd = torch.load(str(fpath), map_location="cpu", weights_only=False)
        box = crop_boxes.get(view.image) if crop_boxes else None
        parsed = _extract_camera_from_frame(fd, view, crop_box=box)
        if parsed is None:
            cam_ok = False
            break
        K, R, t = parsed

        # Hızlı tutarlılık testi: R geçerli SO(3) ve mesh kameranın önünde kadrajda mı?
        if abs(np.linalg.det(R) - 1.0) > 1e-2 or np.max(np.abs(R.T @ R - np.eye(3))) > 1e-2:
            cam_ok = False
            break
        uv, depths = project_points_opencv(verts, K, R, t)
        in_frame = float(
            np.mean(
                (depths > 0.0)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < view.width)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < view.height)
            )
        )
        if in_frame < 0.40:
            cam_ok = False
            break

        cameras.append(
            {
                "image": view.image,
                "width": view.width,
                "height": view.height,
                "K": K.tolist(),
                "R": R.tolist(),
                "t": t.tolist(),
                "kind": view.kind,
            }
        )

    # 3. Native kamera dönüşümü takılırsa otomatik PnP yedeğine geç (§4.4)
    if not cam_ok:
        emb_path = Path(flame_dir) / "mediapipe_landmark_embedding.npz"
        if face_landmarker_model is not None and emb_path.is_file():
            from core_b.recover_cameras import recover_cameras_for_views

            cameras, pnp_warns = recover_cameras_for_views(
                verts, flame.faces, views, emb_path, face_landmarker_model
            )
            warnings.extend(pnp_warns)
            warnings.append(
                {
                    "code": "camera_fallback_pnp",
                    "image": "all",
                    "message_tr": "Kameralar yedek PnP yöntemiyle orijinal çözünürlükte geri kazanıldı.",
                }
            )
        else:
            raise RuntimeError(
                "Pixel3DMM kamera dışa aktarımı doğrulamadan geçemedi ve PnP yedeği için "
                "face_landmarker_model / mediapipe_landmark_embedding.npz bulunamadı."
            )

    return save_core_outputs(
        core_dir,
        verts,
        flame.faces,
        cameras,
        core_name="B-P",
        version=version,
        timings_s=timings_s or {},
        scale_source="model",
        warnings=warnings,
    )
