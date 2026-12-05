"""Ortak video kare seçici (`ortak_sozlesme.md` §5 — Plan A ve Plan B ortak kullanır).

Görevi:
- 5–10 sn baş çevirme videosundan OpenCV ile aday kareler örnekler (döndürme meta verisi korunur).
- Her karede MediaPipe ile yüz varlığı + yaw açısı ve Laplacian varyansı ile netlik ölçer.
- Netlik + yaw çeşitliliğine göre 6–10 en iyi kareyi seçer (toplam görüş ≤ 16 sınırına uyar).
- Seçilen kareleri `10_f00.png`, `10_f01.png`, ... adıyla `inputs_dir` içine yazar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CandidateFrame:
    """Videodan örneklenmiş tek aday kare."""

    frame_index: int
    timestamp_s: float
    sharpness: float
    yaw_deg: float
    has_face: bool
    width: int
    height: int


def select_diverse_sharp_indices(
    sharpness: Sequence[float],
    yaw_deg: Sequence[float],
    valid_mask: Sequence[bool],
    *,
    num_select: int = 8,
    min_sharpness_ratio: float = 0.25,
) -> List[int]:
    """Yaw çeşitliliği ve netliğe göre en iyi `num_select` kare indeksini seçer.

    Algoritma:
    1. Yalnız `valid_mask == True` kareler değerlendirilir; çok bulanık kareler
       (medyan netliğin `min_sharpness_ratio` altındakiler) mümkünse elenir.
    2. Gözlenen `[min_yaw, max_yaw]` aralığı `num_select` eşit açısal kovaya bölünür;
       her kovadan en yüksek netlikli kare seçilir.
    3. Boş kovalar yüzünden eksik kalan slotlar, seçilmiş karelere açısal mesafesi
       yüksek ve netliği iyi olan kalan karelerle tamamlanır.
    4. Sonuç artan yaw (veya zaman) düzeninde deterministik olarak döner.
    """
    n = len(sharpness)
    if n == 0 or num_select <= 0:
        return []
    if len(yaw_deg) != n or len(valid_mask) != n:
        raise ValueError("sharpness, yaw_deg ve valid_mask aynı uzunlukta olmalı")

    sharp_arr = np.asarray(sharpness, dtype=np.float64)
    yaw_arr = np.asarray(yaw_deg, dtype=np.float64)
    valid_idx = [i for i in range(n) if bool(valid_mask[i]) and np.isfinite(sharp_arr[i]) and np.isfinite(yaw_arr[i])]
    if not valid_idx:
        return []

    k = min(int(num_select), len(valid_idx))
    if len(valid_idx) <= k:
        return sorted(valid_idx)

    # Aşırı bulanık kareleri filtrele (yeterli aday kalıyorsa)
    med_sharp = float(np.median(sharp_arr[valid_idx]))
    sharp_thresh = med_sharp * float(min_sharpness_ratio)
    filtered = [i for i in valid_idx if sharp_arr[i] >= sharp_thresh]
    pool = filtered if len(filtered) >= k else valid_idx

    y_min = float(np.min(yaw_arr[pool]))
    y_max = float(np.max(yaw_arr[pool]))

    selected: List[int] = []
    used = set()

    if y_max - y_min > 1e-3:
        edges = np.linspace(y_min, y_max, k + 1)
        for b in range(k):
            lo, hi = edges[b], edges[b + 1]
            in_bin = [
                i
                for i in pool
                if i not in used and (lo <= yaw_arr[i] <= hi if b == k - 1 else lo <= yaw_arr[i] < hi)
            ]
            if in_bin:
                best = max(in_bin, key=lambda idx: sharp_arr[idx])
                selected.append(best)
                used.add(best)
    else:
        # Yaw bilgisi sabitse zaman/indeks kovalarıyla yay
        chunks = np.array_split(sorted(pool), k)
        for ch in chunks:
            if len(ch) > 0:
                best = max((int(i) for i in ch), key=lambda idx: sharp_arr[idx])
                selected.append(best)
                used.add(best)

    # Eksik slotları en iyi açısal boşluk * netlik skoruyla doldur
    max_s = max(float(np.max(sharp_arr[pool])), 1e-9)
    yaw_span = max(y_max - y_min, 1.0)
    while len(selected) < k:
        rem = [i for i in pool if i not in used]
        if not rem:
            break
        if selected:
            def _score(idx: int) -> float:
                min_ang = min(abs(yaw_arr[idx] - yaw_arr[s]) for s in selected) / yaw_span
                norm_s = sharp_arr[idx] / max_s
                return 0.65 * min_ang + 0.35 * norm_s
            best = max(rem, key=_score)
        else:
            best = max(rem, key=lambda idx: sharp_arr[idx])
        selected.append(best)
        used.add(best)

    return sorted(selected)


def _laplacian_sharpness(bgr: np.ndarray, bbox: Optional[Tuple[int, int, int, int]] = None) -> float:
    """Yüz kırpığı (veya merkez bölge) üzerinde Laplacian varyansı ile netlik ölçer."""
    import cv2

    h, w = bgr.shape[:2]
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(x1 + 1, min(w, x2))
        y2 = max(y1 + 1, min(h, y2))
        crop = bgr[y1:y2, x1:x2]
    else:
        crop = bgr[h // 5 : (4 * h) // 5, w // 5 : (4 * w) // 5]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Farklı çözünürlüklerde kıyaslanabilirlik için sabit kenara normalize et
    if max(gray.shape[:2]) > 512:
        scale = 512.0 / max(gray.shape[:2])
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _estimate_yaw_from_landmarks(lms: Any) -> float:
    """MediaPipe 478 noktadan yaklaşık yaw açısı (derece) kestirir.

    Burun ucu (1) ile sol/sağ göz dış köşeleri (33, 263) arasındaki yatay asimetriyi
    kullanır; dönüşüm matrisi yoksa bile kararlı, hızlı ve işareti tutarlıdır.
    """
    nose_x = float(lms[1].x)
    left_eye_x = float(lms[33].x)
    right_eye_x = float(lms[263].x)
    mid_x = 0.5 * (left_eye_x + right_eye_x)
    half_span = max(abs(right_eye_x - left_eye_x) * 0.5, 1e-4)
    ratio = float(np.clip((nose_x - mid_x) / half_span, -1.5, 1.5))
    return float(math.degrees(math.atan(ratio)))


def extract_video_frames(
    video_path: Path | str,
    inputs_dir: Path | str,
    *,
    existing_still_count: int = 3,
    target_frames: int = 8,
    max_total_views: int = 16,
    sample_fps: float = 4.0,
    face_landmarker_model: Optional[Path | str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Videodan en net ve yaw açısından çeşitli kareleri seçip `inputs_dir`'e PNG olarak yazar.

    Dönüş:
        entries: `inputs.json` uyumlu sözlük listesi (`10_f00.png`, ...)
        warnings: Türkçe F2/video uyarıları
    """
    import cv2

    vpath = Path(video_path)
    out_dir = Path(inputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings: List[Dict[str, Any]] = []

    budget = max(0, min(int(target_frames), int(max_total_views) - int(existing_still_count)))
    if budget == 0:
        return [], warnings

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        warnings.append(
            {
                "code": "video_unreadable",
                "image": vpath.name,
                "message_tr": "Video açılamadı; model yalnızca fotoğraflarla üretilecek.",
            }
        )
        return [], warnings

    # iPhone/Samsung dikey videolarında (rotation=-90) otomatik yön düzeltmeyi garanti et
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        try:
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        except Exception:
            pass

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 1.0 or fps > 240.0:
        fps = 30.0
    step = max(1, int(round(fps / max(0.5, float(sample_fps)))))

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

    candidates: List[CandidateFrame] = []
    cached_bgr: List[np.ndarray] = []

    frame_idx = 0
    max_candidates = 80
    try:
        while len(candidates) < max_candidates:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            h, w = bgr.shape[:2]
            has_face = True
            yaw_deg = float(frame_idx)  # MediaPipe yoksa zaman tabanlı yayılım
            bbox = None

            if landmarker is not None and mp_mod is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_im = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect(mp_im)
                if not res.face_landmarks:
                    has_face = False
                else:
                    lms = res.face_landmarks[0]
                    xs = [lm.x * w for lm in lms]
                    ys = [lm.y * h for lm in lms]
                    bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
                    if res.facial_transformation_matrixes:
                        R = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3]
                        yaw_deg = float(math.degrees(math.atan2(R[0, 2], R[2, 2])))
                    else:
                        yaw_deg = _estimate_yaw_from_landmarks(lms)

            sharp = _laplacian_sharpness(bgr, bbox=bbox) if has_face else 0.0
            candidates.append(
                CandidateFrame(
                    frame_index=frame_idx,
                    timestamp_s=frame_idx / fps,
                    sharpness=sharp,
                    yaw_deg=yaw_deg,
                    has_face=has_face,
                    width=w,
                    height=h,
                )
            )
            cached_bgr.append(bgr)
            frame_idx += 1
    finally:
        cap.release()
        if landmarker is not None:
            landmarker.close()

    if not candidates:
        warnings.append(
            {
                "code": "video_empty",
                "image": vpath.name,
                "message_tr": "Videodan kullanılabilir kare çıkarılamadı; yalnız fotoğraflarla devam ediliyor.",
            }
        )
        return [], warnings

    chosen = select_diverse_sharp_indices(
        [c.sharpness for c in candidates],
        [c.yaw_deg for c in candidates],
        [c.has_face for c in candidates],
        num_select=budget,
    )

    if not chosen:
        warnings.append(
            {
                "code": "no_face",
                "image": vpath.name,
                "message_tr": "Videoda yüz tespit edilemedi; yalnız fotoğraflarla devam ediliyor.",
            }
        )
        return [], warnings

    entries: List[Dict[str, Any]] = []
    for out_i, cand_i in enumerate(chosen):
        c = candidates[cand_i]
        fname = f"10_f{out_i:02d}.png"
        cv2.imwrite(str(out_dir / fname), cached_bgr[cand_i])
        entries.append(
            {
                "image": fname,
                "original_filename": f"{vpath.name}#frame{c.frame_index}",
                "width": c.width,
                "height": c.height,
                "kind": "video",
                "yaw_deg": round(c.yaw_deg, 2) if landmarker is not None else None,
                "exif_f35_mm": None,
                "sharpness": round(c.sharpness, 2),
                "timestamp_s": round(c.timestamp_s, 3),
            }
        )

    return entries, warnings
