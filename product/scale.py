"""İris çapı (11.7 mm) ile metrik ölçek doğrulama (`product/scale.py`).

İnsan iris yatay çapı popülasyonda dar bir aralıktadır (~11.7 ± 0.5 mm). Ön fotoğraftaki
MediaPipe iris noktalarının (468–477) 2D çapı ile modeldeki göz derinliği ve iç kamera
odağı üzerinden gerçek metre ölçeği doğrulanır. Aşırı sapan ölçümler `[0.85, 1.18]`
aralığına kırpılarak FLAME metrik önseli korunur.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HUMAN_IRIS_DIAMETER_M = 0.0117  # 11.7 mm

# MediaPipe 478-nokta iris çevre indeksleri (sağ: 469..472, sol: 474..477)
RIGHT_IRIS_RING = (469, 470, 471, 472)
LEFT_IRIS_RING = (474, 475, 476, 477)


def _measure_iris_px_from_landmarks(lms: Any, width: int, height: int) -> Optional[float]:
    if len(lms) < 478:
        return None
    diams = []
    for ring in (RIGHT_IRIS_RING, LEFT_IRIS_RING):
        pts = np.array([[lms[i].x * width, lms[i].y * height] for i in ring], dtype=np.float64)
        # Yatay ve dikey çap ortalaması
        d1 = float(np.linalg.norm(pts[0] - pts[2]))
        d2 = float(np.linalg.norm(pts[1] - pts[3]))
        d = 0.5 * (d1 + d2)
        if d > 2.0:
            diams.append(d)
    return float(np.mean(diams)) if diams else None


def calibrate_scale_with_iris(
    verts: np.ndarray,
    cameras: List[Dict[str, Any]],
    inputs_dir: Path | str,
    *,
    eye_vertex_indices: Optional[np.ndarray] = None,
    face_landmarker_model: Optional[Path | str] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]], str, float]:
    """Ön fotoğraftaki iris çapıyla mesh ve kameraları metrik ölçeğe kalibre eder.

    Dönüş: `(verts_scaled, cameras_scaled, scale_source, factor)`
    """
    if face_landmarker_model is None or not Path(face_landmarker_model).is_file():
        return verts, cameras, "model", 1.0

    front_cam = next((c for c in cameras if c.get("kind") == "front"), cameras[0] if cameras else None)
    if front_cam is None:
        return verts, cameras, "model", 1.0

    img_path = Path(inputs_dir) / str(front_cam["image"])
    if not img_path.is_file():
        return verts, cameras, "model", 1.0

    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        from PIL import Image

        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_landmarker_model)),
            num_faces=1,
        )
        with mp_vision.FaceLandmarker.create_from_options(opts) as lm:
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return verts, cameras, "model", 1.0

        iris_px = _measure_iris_px_from_landmarks(res.face_landmarks[0], w, h)
        if iris_px is None or iris_px < 4.0:
            return verts, cameras, "model", 1.0

        K = np.asarray(front_cam["K"], dtype=np.float64)
        R = np.asarray(front_cam["R"], dtype=np.float64)
        t = np.asarray(front_cam["t"], dtype=np.float64).reshape(3)
        f_px = 0.5 * (K[0, 0] + K[1, 1])

        v_eye = verts[eye_vertex_indices] if eye_vertex_indices is not None and len(eye_vertex_indices) > 0 else verts
        z_eye_model = float(np.median((v_eye.astype(np.float64) @ R.T + t[None, :])[:, 2]))
        if z_eye_model <= 0.05:
            return verts, cameras, "model", 1.0

        z_eye_true = HUMAN_IRIS_DIAMETER_M * f_px / iris_px
        raw_factor = z_eye_true / z_eye_model
        factor = float(np.clip(raw_factor, 0.85, 1.18))

        verts_scaled = (verts.astype(np.float64) * factor).astype(np.float32)
        cams_scaled = []
        for c in cameras:
            c2 = dict(c)
            c2["t"] = (np.asarray(c["t"], dtype=np.float64) * factor).tolist()
            cams_scaled.append(c2)
        return verts_scaled, cams_scaled, "iris", factor
    except Exception:
        return verts, cameras, "model", 1.0
