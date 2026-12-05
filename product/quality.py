"""F2 fotoğraf kalite ve poz kontrolü (`product/quality.py` — ortak_sozlesme.md §5.3).

Standart uyarı kodları ve teknik olmayan Türkçe metinler:
- `no_face`, `face_too_small`, `blurry`, `too_dark`, `too_bright`, `wrong_pose`, `left_right_swapped`
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

WARNING_MESSAGES_TR: Dict[str, str] = {
    "no_face": "Bu fotoğrafta yüz tespit edilemedi; lütfen yüzünüz kadrajın ortasında olacak şekilde tekrar çekin.",
    "face_too_small": "Yüz fotoğrafta biraz uzak kalmış; kameraya biraz daha yaklaşıp tekrar çekebilirsiniz.",
    "blurry": "Fotoğraf biraz bulanık görünüyor; lütfen telefonu sabit tutup daha net bir kare çekin.",
    "too_dark": "Fotoğraf biraz karanlık; daha aydınlık ve eşit ışıklı bir ortamda çekmeniz sonucu iyileştirir.",
    "too_bright": "Fotoğrafta aşırı parlama var; doğrudan ışık/flaş olmadan çekmeniz önerilir.",
    "wrong_pose": "Baş açısı beklenen pozdan biraz farklı görünüyor; örnek poz çizimine göre kontrol edin.",
    "left_right_swapped": "Sağ ve sol çapraz fotoğrafların yerleri karışmış olabilir; lütfen yükleme alanlarını kontrol edin.",
}

EXPECTED_YAW_RANGES: Dict[str, Tuple[float, float]] = {
    "front": (-20.0, 20.0),
    "right45": (15.0, 75.0),
    "left45": (-75.0, -15.0),
    "right90": (50.0, 110.0),
    "left90": (-110.0, -50.0),
}


def _discrete_laplacian_var(gray: np.ndarray) -> float:
    """Saf NumPy 4-komşulu Laplacian varyansı (OpenCV olmasa da deterministik çalışır)."""
    g = gray.astype(np.float64)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def _make_warning(code: str, image: str, detail: Optional[str] = None) -> Dict[str, str]:
    msg = WARNING_MESSAGES_TR.get(code, "Fotoğraf kalitesini kontrol etmeniz önerilir.")
    if detail:
        msg = f"{msg} ({detail})"
    return {"code": code, "image": image, "message_tr": msg}


def check_inputs_quality(
    inputs_dir: Path | str,
    entries: List[Dict[str, Any]],
    *,
    face_landmarker_model: Optional[Path | str] = None,
    blur_threshold: float = 35.0,
    dark_threshold: float = 42.0,
    bright_threshold: float = 225.0,
    min_face_area_ratio: float = 0.04,
) -> Tuple[List[Dict[str, str]], bool]:
    """`inputs/` içindeki fotoğraflarda F2 kalite ve poz kontrollerini yapar.

    Dönüş: `(warnings, fatal_missing_face)` — zorunlu 3 fotoğraftan birinde yüz yoksa
    uyarı üretir; diğer sorunlar uyarı verir ama üretimi durdurmaz.
    """
    in_path = Path(inputs_dir)
    warnings: List[Dict[str, str]] = []
    fatal_missing = False

    landmarker = None
    mp_mod = None
    if face_landmarker_model is not None and Path(face_landmarker_model).is_file():
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            mp_mod = mp
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(face_landmarker_model)),
                num_faces=1,
                output_facial_transformation_matrixes=True,
            )
            landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        except Exception:
            landmarker = None

    yaws_by_kind: Dict[str, float] = {}
    try:
        for entry in entries:
            kind = str(entry.get("kind", "video"))
            if kind == "video":
                continue
            img_name = str(entry["image"])
            p = in_path / img_name
            if not p.is_file():
                continue

            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB"))
            h, w = rgb.shape[:2]
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

            # 1. Işık kontrolü
            mean_luma = float(gray.mean())
            if mean_luma < dark_threshold:
                warnings.append(_make_warning("too_dark", img_name))
            elif mean_luma > bright_threshold:
                warnings.append(_make_warning("too_bright", img_name))

            # 2. MediaPipe yüz + poz kontrolü (varsa)
            roi = gray[h // 5 : (4 * h) // 5, w // 5 : (4 * w) // 5]
            if landmarker is not None and mp_mod is not None:
                mp_im = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect(mp_im)
                if not res.face_landmarks:
                    warnings.append(_make_warning("no_face", img_name))
                    if kind in ("front", "right45", "left45"):
                        fatal_missing = True
                else:
                    lms = res.face_landmarks[0]
                    xs = [lm.x * w for lm in lms]
                    ys = [lm.y * h for lm in lms]
                    x1, y1 = max(0, int(min(xs))), max(0, int(min(ys)))
                    x2, y2 = min(w, int(max(xs))), min(h, int(max(ys)))
                    face_ratio = ((x2 - x1) * (y2 - y1)) / float(max(1, w * h))
                    if face_ratio < min_face_area_ratio:
                        warnings.append(_make_warning("face_too_small", img_name))
                    if x2 > x1 + 8 and y2 > y1 + 8:
                        roi = gray[y1:y2, x1:x2]

                    if res.facial_transformation_matrixes:
                        R = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3]
                        yaw = float(math.degrees(math.atan2(R[0, 2], R[2, 2])))
                        entry["yaw_deg"] = round(yaw, 2)
                        yaws_by_kind[kind] = yaw
                        if kind in EXPECTED_YAW_RANGES:
                            lo, hi = EXPECTED_YAW_RANGES[kind]
                            if not (lo <= yaw <= hi):
                                warnings.append(_make_warning("wrong_pose", img_name))

            # 3. Bulanıklık kontrolü (512 px'e ölçekli ROI Laplacian varyansı)
            scale = min(1.0, 512.0 / float(max(roi.shape[:2])))
            if scale < 1.0:
                step = max(1, int(round(1.0 / scale)))
                roi_small = roi[::step, ::step]
            else:
                roi_small = roi
            if _discrete_laplacian_var(roi_small) < blur_threshold:
                warnings.append(_make_warning("blurry", img_name))

        # 4. Sağ / sol yer değiştirme kontrolü
        if "right45" in yaws_by_kind and "left45" in yaws_by_kind:
            if yaws_by_kind["right45"] < -10.0 and yaws_by_kind["left45"] > 10.0:
                warnings.append(_make_warning("left_right_swapped", "01_sag45.png / 02_sol45.png"))
    finally:
        if landmarker is not None:
            landmarker.close()

    return warnings, fatal_missing
