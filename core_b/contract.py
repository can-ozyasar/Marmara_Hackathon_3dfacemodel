"""Ortak çıktı sözleşmesi (ortak_sozlesme.md §5) okuma/yazma yardımcıları.

Sözleşme klasör yapısı:
    out/<kisi_id>/inputs/
        00_on.png, 01_sag45.png, 02_sol45.png, [03_sag90.png, 04_sol90.png], [10_f00.png ...]
        inputs.json
    out/<kisi_id>/core/
        mesh.npz        verts: (5023, 3) float32 (FLAME kanonik, METRE), faces: (9976, 3) int32
        cameras.json    her görüntü için orijinal çözünürlükte K, R, t (OpenCV dünya→kamera), kind
        meta.json       core, version, timings_s, scale_source, warnings
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

EXPECTED_NUM_VERTS = 5023
EXPECTED_NUM_FACES = 9976

VALID_CORES = frozenset({"A", "B-P", "B-V", "H"})
VALID_KINDS = frozenset({"front", "right45", "left45", "right90", "left90", "extra", "video"})
VALID_SCALE_SOURCES = frozenset({"iris", "model"})


@dataclass
class InputView:
    """`out/<kisi_id>/inputs/` içindeki tek bir düzeltilmiş görüş."""

    image: str
    path: Path
    width: int
    height: int
    kind: str
    original_filename: Optional[str] = None
    yaw_deg: Optional[float] = None
    exif_f35_mm: Optional[float] = None


def infer_kind_from_filename(filename: str) -> str:
    """Dosya adından standart görüş türünü kestirir (`00_on.png` -> `front`)."""
    stem = Path(filename).stem.lower()
    if "on" in stem or "front" in stem:
        return "front"
    if "sag90" in stem or "right90" in stem or "r90" in stem:
        return "right90"
    if "sol90" in stem or "left90" in stem or "l90" in stem:
        return "left90"
    if "sag45" in stem or "right45" in stem or "r45" in stem:
        return "right45"
    if "sol45" in stem or "left45" in stem or "l45" in stem:
        return "left45"
    if "extra" in stem:
        return "extra"
    return "video"


def load_inputs_manifest(inputs_dir: Path | str, max_views: Optional[int] = None) -> List[InputView]:
    """`inputs/` klasöründen sıralı görüş listesini yükler.

    Önce `inputs.json` varsa onu kullanır; yoksa PNG dosyalarını ad sırasıyla tarar.
    Dosya adı metin sırası = görüş sırasıdır (VGGTFace ile uyumlu).
    """
    inputs_path = Path(inputs_dir)
    if not inputs_path.is_dir():
        raise FileNotFoundError(f"Girdi klasörü bulunamadı: {inputs_path}")

    manifest_path = inputs_path / "inputs.json"
    views: List[InputView] = []

    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = raw.get("images", raw) if isinstance(raw, dict) else raw
        if not isinstance(entries, list):
            raise ValueError(f"Geçersiz inputs.json biçimi: {manifest_path}")

        for item in entries:
            img_name = item["image"]
            img_path = inputs_path / img_name
            if not img_path.is_file():
                raise FileNotFoundError(f"inputs.json içinde belirtilen görüntü yok: {img_path}")
            views.append(
                InputView(
                    image=img_name,
                    path=img_path,
                    width=int(item["width"]),
                    height=int(item["height"]),
                    kind=str(item.get("kind") or infer_kind_from_filename(img_name)),
                    original_filename=item.get("original_filename"),
                    yaw_deg=float(item["yaw_deg"]) if item.get("yaw_deg") is not None else None,
                    exif_f35_mm=(
                        float(item["exif_f35_mm"]) if item.get("exif_f35_mm") is not None else None
                    ),
                )
            )
        # Ad sırasını koru (00_on, 01_sag45, ..., 10_f00)
        views.sort(key=lambda v: v.image)
    else:
        from PIL import Image

        pngs = sorted(p for p in inputs_path.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        if not pngs:
            raise FileNotFoundError(f"Girdi klasöründe PNG dosyası yok: {inputs_path}")
        for img_path in pngs:
            with Image.open(img_path) as im:
                w, h = im.size
            views.append(
                InputView(
                    image=img_path.name,
                    path=img_path,
                    width=w,
                    height=h,
                    kind=infer_kind_from_filename(img_path.name),
                )
            )

    if max_views is not None and len(views) > max_views:
        views = views[:max_views]
    return views


def save_core_outputs(
    core_dir: Path | str,
    verts: np.ndarray,
    faces: np.ndarray,
    cameras: Sequence[Dict[str, Any]],
    *,
    core_name: str,
    version: str,
    timings_s: Dict[str, float],
    scale_source: str = "model",
    warnings: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Ortak sözleşmeye birebir uygun `mesh.npz`, `cameras.json` ve `meta.json` yazar."""
    if core_name not in VALID_CORES:
        raise ValueError(f"Geçersiz core adı: {core_name!r} (beklenen: {sorted(VALID_CORES)})")
    if scale_source not in VALID_SCALE_SOURCES:
        raise ValueError(
            f"Geçersiz scale_source: {scale_source!r} (beklenen: {sorted(VALID_SCALE_SOURCES)})"
        )

    verts_arr = np.asarray(verts, dtype=np.float32)
    faces_arr = np.asarray(faces, dtype=np.int32)

    if verts_arr.shape != (EXPECTED_NUM_VERTS, 3):
        raise ValueError(
            f"verts şekli {(EXPECTED_NUM_VERTS, 3)} olmalı, gelen: {verts_arr.shape}"
        )
    if faces_arr.shape != (EXPECTED_NUM_FACES, 3):
        raise ValueError(
            f"faces şekli {(EXPECTED_NUM_FACES, 3)} olmalı, gelen: {faces_arr.shape}"
        )
    if not np.all(np.isfinite(verts_arr)):
        raise ValueError("verts içinde NaN veya Inf değer var!")

    out_path = Path(core_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    np.savez(out_path / "mesh.npz", verts=verts_arr, faces=faces_arr)

    serialized_cams: List[Dict[str, Any]] = []
    for cam in cameras:
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64).reshape(3)
        if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,):
            raise ValueError(f"Kamera matris boyutları hatalı ({cam.get('image')})")
        if not (np.all(np.isfinite(K)) and np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            raise ValueError(f"Kamera matrislerinde NaN/Inf var ({cam.get('image')})")
        kind = str(cam["kind"])
        if kind not in VALID_KINDS:
            raise ValueError(f"Geçersiz kamera kind: {kind!r}")
        serialized_cams.append(
            {
                "image": str(cam["image"]),
                "width": int(cam["width"]),
                "height": int(cam["height"]),
                "K": K.tolist(),
                "R": R.tolist(),
                "t": t.tolist(),
                "kind": kind,
            }
        )

    (out_path / "cameras.json").write_text(
        json.dumps(serialized_cams, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    meta = {
        "core": core_name,
        "version": version,
        "timings_s": {str(k): round(float(v), 4) for k, v in timings_s.items()},
        "scale_source": scale_source,
        "warnings": list(warnings or []),
    }
    (out_path / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_path
