"""Girdi düzeltme modülü (`product/inputs.py` — ortak_sozlesme.md §3 adım 0).

- Telefon fotoğraflarının EXIF yönünü uygular (`ImageOps.exif_transpose`).
- iPhone HEIC/HEIF dosyalarını (`pillow-heif` varsa) açar.
- EXIF 35 mm eşdeğer odak uzaklığını (tag 41989) okur.
- Tüm görüntüleri standart ad sırasıyla PNG olarak `out/<kisi_id>/inputs/` altına yazar:
    00_on.png, 01_sag45.png, 02_sol45.png, [03_sag90.png, 04_sol90.png], [10_f00.png ...]
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps

# 200 MP Samsung Ultra gibi yüksek çözünürlüklü telefon fotoğraflarında DecompressionBombError'ı önle
Image.MAX_IMAGE_PIXELS = None

try:
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:
    pass


SLOT_ORDER: Tuple[Tuple[str, str], ...] = (
    ("front", "00_on.png"),
    ("right45", "01_sag45.png"),
    ("left45", "02_sol45.png"),
    ("right90", "03_sag90.png"),
    ("left90", "04_sol90.png"),
)

EXIF_TAG_FOCAL_LENGTH_35MM = 41989


def extract_exif_f35_mm(im: Image.Image) -> Optional[float]:
    """Görüntü EXIF meta verisinden 35 mm eşdeğer odak uzaklığını okur (yoksa None)."""
    try:
        exif = im.getexif()
        if not exif:
            return None
        val = exif.get(EXIF_TAG_FOCAL_LENGTH_35MM)
        if val is None and hasattr(exif, "get_ifd"):
            # EXIF alt IFD (0x8769)
            exif_ifd = exif.get_ifd(0x8769)
            if exif_ifd:
                val = exif_ifd.get(EXIF_TAG_FOCAL_LENGTH_35MM)
        if val is not None:
            f = float(val)
            if 10.0 <= f <= 250.0:
                return f
    except Exception:
        return None
    return None


def prepare_inputs_dir(
    slot_files: Dict[str, Path | str],
    inputs_dir: Path | str,
    *,
    extra_files: Optional[Sequence[Path | str]] = None,
    video_path: Optional[Path | str] = None,
    face_landmarker_model: Optional[Path | str] = None,
    max_side_px: int = 2048,
    max_total_views: int = 16,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Yüklenen fotoğraf (ve opsiyonel ek açılar / video) dosyalarını `out/<kisi_id>/inputs/` formatına çevirir.

    `slot_files`: `{"front": path, "right45": path, "left45": path, ...}`
    `extra_files`: Ek fotoğraf yolları (ör. 10 açılı çekimler veya zaman damgalı dosyalar).
    Dönüş: `(entries, warnings)` ve `inputs.json` diske yazılır.
    """
    out_dir = Path(inputs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    def _convert_one(src_path: Path, target_name: str, kind: str) -> None:
        if not src_path.is_file():
            raise FileNotFoundError(f"Fotoğraf bulunamadı ({kind}): {src_path}")
        with Image.open(src_path) as raw_im:
            f35 = extract_exif_f35_mm(raw_im)
            im = ImageOps.exif_transpose(raw_im).convert("RGB")
            w, h = im.size
            if max(w, h) > max_side_px:
                scale = max_side_px / float(max(w, h))
                w = max(1, int(round(w * scale)))
                h = max(1, int(round(h * scale)))
                im = im.resize((w, h), resample=Image.Resampling.LANCZOS)
            im.save(out_dir / target_name, format="PNG")

        entries.append(
            {
                "image": target_name,
                "original_filename": src_path.name,
                "width": w,
                "height": h,
                "kind": kind,
                "yaw_deg": None,
                "exif_f35_mm": f35,
            }
        )

    for kind, target_name in SLOT_ORDER:
        src = slot_files.get(kind)
        if not src:
            continue
        _convert_one(Path(src), target_name, kind)

    if extra_files:
        for idx, extra_src in enumerate(extra_files):
            if len(entries) >= max_total_views:
                break
            _convert_one(Path(extra_src), f"05_extra{idx:02d}.png", "extra")

    if video_path is not None and Path(video_path).is_file():
        try:
            from product.frames import extract_video_frames

            vid_entries, vid_warnings = extract_video_frames(
                video_path=video_path,
                inputs_dir=out_dir,
                existing_still_count=len(entries),
                target_frames=8,
                max_total_views=max_total_views,
                face_landmarker_model=face_landmarker_model,
            )
            entries.extend(vid_entries)
            warnings.extend(vid_warnings)
        except Exception as exc:
            warnings.append(
                {
                    "code": "video_error",
                    "image": Path(video_path).name,
                    "message_tr": f"Video işlenirken sorun çıktı ({exc}); model yalnız fotoğraflarla üretiliyor.",
                }
            )

    (out_dir / "inputs.json").write_text(
        json.dumps(entries, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return entries, warnings
