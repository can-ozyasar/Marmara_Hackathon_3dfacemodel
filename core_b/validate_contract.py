"""Ortak çıktı sözleşmesi doğrulayıcı ve 2D kamera bindirme (overlay) aracı.

Kullanım:
    python -m core_b.validate_contract out/kisi_01 --overlay-dir out/kisi_01/debug_overlays
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from core_b.camera_utils import project_points_opencv
from core_b.contract import (
    EXPECTED_NUM_FACES,
    EXPECTED_NUM_VERTS,
    VALID_CORES,
    VALID_KINDS,
    VALID_SCALE_SOURCES,
    load_inputs_manifest,
)


@dataclass
class ValidationReport:
    ok: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def _triangle_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)


def render_projection_overlay(
    image_path: Path,
    verts: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    out_path: Path,
    *,
    stride: int = 1,
) -> float:
    """Mesh noktalarını orijinal fotoğraf üzerine yarı şeffaf yeşil noktalar olarak çizer.

    Dönüş: görüntü sınırları içine düşen (ve z > 0 olan) vertex oranı [0, 1].
    """
    from PIL import Image, ImageDraw

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size

    uv, depths = project_points_opencv(verts[:: max(1, stride)], K, R, t)
    in_front = depths > 0.0
    in_bounds = (
        in_front
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < h)
    )
    visible_ratio = float(in_bounds.mean()) if len(in_bounds) else 0.0

    draw = ImageDraw.Draw(rgb)
    radius = max(1, int(round(min(w, h) / 700.0)))
    for u, v in uv[in_bounds]:
        ui, vi = int(round(u)), int(round(v))
        draw.ellipse((ui - radius, vi - radius, ui + radius, vi + radius), fill=(0, 255, 96))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(out_path)
    return visible_ratio


def validate_person_dir(
    person_dir: Path | str,
    *,
    overlay_dir: Optional[Path | str] = None,
) -> ValidationReport:
    """`out/<kisi_id>` klasörünü ortak sözleşmeye göre uçtan uca doğrular."""
    root = Path(person_dir)
    inputs_dir = root / "inputs"
    core_dir = root / "core"
    report = ValidationReport()

    mesh_path = core_dir / "mesh.npz"
    cams_path = core_dir / "cameras.json"
    meta_path = core_dir / "meta.json"

    for p in (mesh_path, cams_path, meta_path):
        if not p.is_file():
            report.fail(f"Eksik sözleşme dosyası: {p}")

    if not report.ok:
        return report

    # 1. Mesh doğrulaması
    mesh = np.load(mesh_path)
    if "verts" not in mesh or "faces" not in mesh:
        report.fail("mesh.npz içinde 'verts' ve 'faces' anahtarları zorunlu")
        return report

    verts = mesh["verts"]
    faces = mesh["faces"]
    if verts.shape != (EXPECTED_NUM_VERTS, 3):
        report.fail(f"verts şekli hatalı: {verts.shape} (beklenen {(EXPECTED_NUM_VERTS, 3)})")
    if verts.dtype != np.float32:
        report.fail(f"verts tipi float32 olmalı, gelen: {verts.dtype}")
    if faces.shape != (EXPECTED_NUM_FACES, 3):
        report.fail(f"faces şekli hatalı: {faces.shape} (beklenen {(EXPECTED_NUM_FACES, 3)})")
    if faces.dtype != np.int32:
        report.fail(f"faces tipi int32 olmalı, gelen: {faces.dtype}")
    if not np.all(np.isfinite(verts)):
        report.fail("verts içinde NaN veya Inf değer var")
        return report

    if faces.size > 0 and (faces.min() < 0 or faces.max() >= verts.shape[0]):
        report.fail(f"faces indeks sınır dışı: [{faces.min()}, {faces.max()}]")

    bbox_min = verts.min(axis=0)
    bbox_max = verts.max(axis=0)
    extent = bbox_max - bbox_min  # metre olmalı: kafa genelde ~0.16–0.32 m
    report.stats["bbox_extent_m"] = [round(float(x), 4) for x in extent]
    if extent[1] < 0.12 or extent[1] > 0.45:
        report.fail(
            f"Metrik ölçek şüpheli (y yüksekliği = {extent[1]:.4f} m; beklenen ~0.15–0.35 m). "
            "Birim metre yerine mm veya normalize kalmış olabilir!"
        )

    if faces.shape == (EXPECTED_NUM_FACES, 3) and verts.shape == (EXPECTED_NUM_VERTS, 3):
        areas = _triangle_areas(verts.astype(np.float64), faces.astype(np.int64))
        degenerate = int(np.sum(areas <= 1e-12))
        report.stats["min_triangle_area_m2"] = float(areas.min())
        report.stats["degenerate_triangles"] = degenerate
        if degenerate > 0:
            report.warn(f"{degenerate} adet alanı ~0 dejenere üçgen tespit edildi")

    # 2. meta.json doğrulaması
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("core") not in VALID_CORES:
        report.fail(f"meta.json geçersiz core: {meta.get('core')!r}")
    if meta.get("scale_source") not in VALID_SCALE_SOURCES:
        report.fail(f"meta.json geçersiz scale_source: {meta.get('scale_source')!r}")
    if not isinstance(meta.get("timings_s"), dict):
        report.fail("meta.json timings_s sözlük olmalı")
    if not isinstance(meta.get("warnings"), list):
        report.fail("meta.json warnings liste olmalı")

    # 3. cameras.json doğrulaması (+ opsiyonel inputs eşleştirme ve overlay)
    cameras = json.loads(cams_path.read_text(encoding="utf-8"))
    if not isinstance(cameras, list) or len(cameras) == 0:
        report.fail("cameras.json boş veya liste değil")
        return report

    views_by_name = {}
    if inputs_dir.is_dir():
        for v in load_inputs_manifest(inputs_dir):
            views_by_name[v.image] = v

    per_view_stats: Dict[str, Any] = {}
    for cam in cameras:
        img = cam.get("image")
        K = np.asarray(cam.get("K"), dtype=np.float64)
        R = np.asarray(cam.get("R"), dtype=np.float64)
        t = np.asarray(cam.get("t"), dtype=np.float64).reshape(-1)
        w = int(cam.get("width", -1))
        h = int(cam.get("height", -1))
        kind = cam.get("kind")

        if kind not in VALID_KINDS:
            report.fail(f"{img}: geçersiz kind={kind!r}")
        if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,):
            report.fail(f"{img}: K/R/t matris boyutları hatalı")
            continue
        if not (np.all(np.isfinite(K)) and np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
            report.fail(f"{img}: K/R/t içinde NaN/Inf var")
            continue
        if K[0, 0] <= 0 or K[1, 1] <= 0:
            report.fail(f"{img}: odak uzaklığı pozitif değil (fx={K[0,0]}, fy={K[1,1]})")

        # R ortonormal ve sağ el (det ≈ +1) olmalı
        ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
        det_r = float(np.linalg.det(R))
        if ortho_err > 1e-3 or abs(det_r - 1.0) > 1e-3:
            report.fail(f"{img}: R geçerli SO(3) dönüş matrisi değil (ortho_err={ortho_err:.4g}, det={det_r:.4f})")

        # Orijinal görüntü boyutunu kontrol et (kırpım çözünürlüğü kalmamalı!)
        if img in views_by_name:
            v = views_by_name[img]
            if w != v.width or h != v.height:
                report.fail(
                    f"{img}: kamera çözünürlüğü ({w}x{h}) inputs/ tam çözünürlüğüyle ({v.width}x{v.height}) eşleşmiyor!"
                )

        # Mesh kameranın önünde ve kadraj içinde mi?
        uv, depths = project_points_opencv(verts, K, R, t)
        front_ratio = float(np.mean(depths > 0.0))
        in_frame_ratio = float(
            np.mean(
                (depths > 0.0)
                & (uv[:, 0] >= 0.0)
                & (uv[:, 0] < w)
                & (uv[:, 1] >= 0.0)
                & (uv[:, 1] < h)
            )
        )
        per_view_stats[str(img)] = {
            "front_ratio": round(front_ratio, 3),
            "in_frame_ratio": round(in_frame_ratio, 3),
            "median_depth_m": round(float(np.median(depths)), 3),
        }
        if front_ratio < 0.95:
            report.fail(f"{img}: vertexlerin sadece %{front_ratio*100:.1f}'i kameranın önünde (z>0)")
        if in_frame_ratio < 0.30:
            report.warn(
                f"{img}: vertexlerin sadece %{in_frame_ratio*100:.1f}'i görüntü kadrajında — kamera kayması olabilir"
            )

        if overlay_dir is not None and img in views_by_name:
            render_projection_overlay(
                views_by_name[img].path,
                verts,
                K,
                R,
                t,
                Path(overlay_dir) / f"overlay_{img}",
                stride=2,
            )

    report.stats["views"] = per_view_stats
    report.stats["num_cameras"] = len(cameras)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan B ortak sözleşme doğrulayıcı")
    parser.add_argument("person_dir", type=Path, help="out/<kisi_id> klasörü")
    parser.add_argument(
        "--overlay-dir",
        type=Path,
        default=None,
        help="2D kamera-mesh bindirme görsellerinin yazılacağı klasör",
    )
    args = parser.parse_args(argv)

    rep = validate_person_dir(args.person_dir, overlay_dir=args.overlay_dir)
    print(json.dumps({"ok": rep.ok, "errors": rep.errors, "warnings": rep.warnings, "stats": rep.stats}, indent=2, ensure_ascii=False))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
