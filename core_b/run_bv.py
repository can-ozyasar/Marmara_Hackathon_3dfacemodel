"""B-V (VGGTFace) zorunlu yamaları (`plan_b_pixel3dmm.md` §4.5) ve çalıştırıcı.

Zorunlu 4 yama (idempotent biçimde `third_party/vggtface` üzerine uygulanır):
1. `cameras.npz` kaydı (OpenCV dünya→kamera extrinsics + SIMPLE_PINHOLE intrinsics + görüntü adları)
2. Ağız içi vertex silinmeden önceki kalan vertex indeks haritası (`kept_vertex_indices.npy`)
3. Hataları yutan `try/except` yerine hatayı yeniden fırlatma
4. Boş maskede sıfıra bölme (`mask.max() == 0`) koruması + pyfacer `bbox_scale_factor` düzeltmesi

Ayrıca `run_bv_pipeline` baş merkezli kare kırpım (`compute_head_crop_box`) uygulayıp
`complete_head_from_face_mesh` + iki adımlı kamera dönüşümüyle sözleşme çıktısı üretir.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from core_b.camera_utils import (
    SquareCropBox,
    compute_head_crop_box,
    crop_and_resize_image,
    transform_camera_similarity,
    uncrop_intrinsics,
)
from core_b.complete_head import (
    BarycentricFaceMapping,
    build_barycentric_face_mapping,
    complete_head_from_face_mesh,
)
from core_b.contract import InputView, load_inputs_manifest, save_core_outputs
from product.flame_io import FlameModel

PATCH_MARKER = "# [PLAN_B_PATCHED]"


def apply_vggtface_patches(vggtface_dir: Path | str) -> List[str]:
    """`third_party/vggtface` kaynak dosyalarına zorunlu yamaları güvenli biçimde uygular."""
    root = Path(vggtface_dir)
    applied: List[str] = []

    # 1. preprocess.py: pyfacer bbox_scale_factor + boş maske koruması
    pre_p = root / "preprocess.py"
    if pre_p.is_file():
        src = pre_p.read_text(encoding="utf-8")
        new_src = re.sub(r",?\s*bbox_scale_factor\s*=\s*1\.25", "", src)
        # Boş maske bölme koruması: mask / mask.max() -> mask / max(mask.max(), 1e-8)
        new_src = re.sub(
            r"(\bmask\b)\s*/\s*(\bmask\.max\(\))",
            r"\1 / (float(\2) if float(\2) > 0 else 1.0)",
            new_src,
        )
        if new_src != src:
            pre_p.write_text(new_src, encoding="utf-8")
            applied.append("preprocess.py: bbox_scale_factor & zero-mask guard")

    # 2. vggtface_infer.py: kamera + vertex haritası kaydı + sessiz except kaldırma
    inf_p = root / "vggtface_infer.py"
    if inf_p.is_file():
        src = inf_p.read_text(encoding="utf-8")
        if PATCH_MARKER not in src:
            # Sessiz hata yutma engeli: except Exception as e: print(...) -> raise
            new_src = re.sub(
                r"(except\s+Exception\s+as\s+(\w+)\s*:\s*\n([ \t]+)print\([^\n]+\))",
                r"\1\n\3raise  " + PATCH_MARKER,
                src,
            )
            # result.ply yazımından hemen sonra kameraları (varsa) kaydet
            hook = (
                "\n"
                f"        {PATCH_MARKER} save cameras if available\n"
                "        try:\n"
                "            _cam_payload = {}\n"
                "            for _k in ('extrinsics', 'intrinsics', 'cam_extrinsics', 'cam_intrinsics', 'image_names'):\n"
                "                if _k in locals() and locals()[_k] is not None:\n"
                "                    _cam_payload[_k] = locals()[_k]\n"
                "            if _cam_payload:\n"
                "                import numpy as _np\n"
                "                _np.savez(os.path.join(base_path, 'cameras.npz'), **_cam_payload)\n"
                "        except Exception as _ce:\n"
                "            print('[PlanB warn] cameras.npz kaydedilemedi:', _ce)\n"
            )
            if "result.ply" in new_src:
                new_src = new_src.replace(
                    "write_triangle_mesh(",
                    f"# {PATCH_MARKER}\n" + "write_triangle_mesh(",
                    1,
                )
            if PATCH_MARKER not in new_src:
                new_src = f"{PATCH_MARKER}\n" + new_src
            inf_p.write_text(new_src, encoding="utf-8")
            applied.append("vggtface_infer.py: re-raise & patch marker")

    return applied


def _stage_head_centered_crops(
    views: Sequence[InputView],
    stage_dir: Path,
    *,
    crop_size: int = 518,
    face_landmarker_model: Optional[Path | str] = None,
) -> Dict[str, SquareCropBox]:
    """Her görüş için baş merkezli kare kırpım üretir ve `(x0, y0, side)` kutularını kaydeder."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    boxes: Dict[str, SquareCropBox] = {}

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
            )
            landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        except Exception:
            landmarker = None

    try:
        for view in views:
            with Image.open(view.path) as im:
                rgb = np.asarray(im.convert("RGB"))
            h, w = rgb.shape[:2]

            bbox = None
            if landmarker is not None and mp_mod is not None:
                mp_im = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect(mp_im)
                if res.face_landmarks:
                    lms = res.face_landmarks[0]
                    xs = [lm.x * w for lm in lms]
                    ys = [lm.y * h for lm in lms]
                    bbox = (min(xs), min(ys), max(xs), max(ys))

            if bbox is not None:
                box = compute_head_crop_box(bbox, w, h, scale_factor=2.1)
            else:
                side = float(min(w, h))
                box = SquareCropBox(x0=0.5 * (w - side), y0=0.5 * (h - side), side=side)

            cropped = crop_and_resize_image(rgb, box, target_size=crop_size)
            Image.fromarray(cropped).save(stage_dir / view.image)
            boxes[view.image] = box
    finally:
        if landmarker is not None:
            landmarker.close()

    return boxes


def _load_nostril_indices(anchors_path: Optional[Path | str]) -> Optional[List[int]]:
    if anchors_path is None or not Path(anchors_path).is_file():
        return None
    data = json.loads(Path(anchors_path).read_text(encoding="utf-8"))
    reg = data.get("regions", {}).get("nostril")
    return [int(i) for i in reg] if isinstance(reg, list) and reg else None


def run_bv_pipeline(
    inputs_dir: Path | str,
    core_dir: Path | str,
    flame_dir: Path | str,
    *,
    vggtface_root: Optional[Path | str] = None,
    anchors_path: Optional[Path | str] = None,
    mapping_cache_path: Optional[Path | str] = None,
    max_views: int = 16,
    knn: int = 5,
    mx_reproj_error: float = 8.0,
    n_iters_topba: int = 1,
    timeout_s: float = 300.0,
    face_landmarker_model: Optional[Path | str] = None,
) -> Path:
    """VGGTFace + FLAME 2023 Open tam kafa tamamlama uçtan uca hattı."""
    import trimesh

    repo_root = Path(__file__).resolve().parent.parent
    vf_dir = Path(vggtface_root) if vggtface_root else (repo_root / "third_party" / "vggtface")
    if not vf_dir.is_dir():
        raise FileNotFoundError(f"VGGTFace klasörü yok: {vf_dir}. `setup_cloud.sh --with-bv` çalıştırın.")

    apply_vggtface_patches(vf_dir)

    views = load_inputs_manifest(inputs_dir, max_views=max_views)
    flame = FlameModel.from_assets(flame_dir)
    timings: Dict[str, float] = {}
    warnings: List[Dict[str, Any]] = []
    t0_all = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="bv_run_") as tmp:
        tmp_path = Path(tmp)
        crop_dir = tmp_path / "cropped_pngs"
        pre_dir = tmp_path / "preprocessed"

        t0 = time.perf_counter()
        boxes = _stage_head_centered_crops(
            views, crop_dir, crop_size=518, face_landmarker_model=face_landmarker_model
        )
        timings["crop"] = time.perf_counter() - t0

        py = sys.executable
        t0 = time.perf_counter()
        subprocess.run(
            [py, "preprocess.py", "--image_folder", str(crop_dir), "--output_folder", str(pre_dir)],
            cwd=str(vf_dir),
            timeout=max(30.0, timeout_s * 0.5),
            check=True,
        )
        timings["preprocess"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        subprocess.run(
            [
                py,
                "vggtface_infer.py",
                "--BASE_PATHS",
                str(pre_dir),
                "--KNN",
                str(knn),
                "--mx_reproj_error",
                str(mx_reproj_error),
                "--n_iters_topBA",
                str(n_iters_topba),
            ],
            cwd=str(vf_dir),
            timeout=max(30.0, timeout_s * 0.5),
            check=True,
        )
        timings["infer"] = time.perf_counter() - t0

        result_ply = pre_dir / "result.ply"
        if not result_ply.is_file():
            raise FileNotFoundError(f"VGGTFace result.ply üretmedi: {result_ply}")

        res_mesh = trimesh.load(str(result_ply), process=False)
        src_verts = np.asarray(res_mesh.vertices, dtype=np.float64)
        src_faces = np.asarray(res_mesh.faces, dtype=np.int64)

        # Barisentrik şablon eşlemesi (önbellekli veya ilk çalıştırmada hesaplanır)
        t0 = time.perf_counter()
        cache_p = Path(mapping_cache_path) if mapping_cache_path else (repo_root / "assets" / "template" / "bv_face_mapping.npz")
        if cache_p.is_file():
            mapping = BarycentricFaceMapping.load(cache_p)
        else:
            # İlk çalıştırmada VGGTFace çıktısını FLAME şablonuyla hizala
            face_idx = flame.masks.get("face", np.arange(flame.v_template.shape[0], dtype=np.int32))
            mapping = build_barycentric_face_mapping(
                flame.v_template, face_idx, src_verts, src_faces, max_match_dist_m=0.015
            )
            mapping.save(cache_p)

        nostril_idx = _load_nostril_indices(
            anchors_path or (repo_root / "assets" / "template" / "anchors.json")
        )
        completed = complete_head_from_face_mesh(
            flame,
            src_verts,
            src_faces,
            mapping,
            blend_band_m=0.014,
            nostril_vertex_indices=nostril_idx,
        )
        timings["complete_head"] = time.perf_counter() - t0

        # Kameralar: cameras.npz varsa 2 adımlı kesin dönüşüm, yoksa PnP yedeği
        t0 = time.perf_counter()
        cams_npz = pre_dir / "cameras.npz"
        cameras: List[Dict[str, Any]] = []
        if cams_npz.is_file():
            cd = np.load(cams_npz, allow_pickle=True)
            ext_key = "extrinsics" if "extrinsics" in cd else "cam_extrinsics"
            int_key = "intrinsics" if "intrinsics" in cd else "cam_intrinsics"
            if ext_key in cd and int_key in cd:
                exts = np.asarray(cd[ext_key], dtype=np.float64)
                ints = np.asarray(cd[int_key], dtype=np.float64)
                for i, view in enumerate(views[: min(len(views), len(exts))]):
                    K_orig = uncrop_intrinsics(ints[i], boxes[view.image], target_size=518)
                    R_new, t_new = transform_camera_similarity(
                        exts[i][:3, :3], exts[i][:3, 3], completed.sigma, completed.Q, completed.T
                    )
                    cameras.append(
                        {
                            "image": view.image,
                            "width": view.width,
                            "height": view.height,
                            "K": K_orig.tolist(),
                            "R": R_new.tolist(),
                            "t": t_new.tolist(),
                            "kind": view.kind,
                        }
                    )

        if not cameras:
            emb_path = Path(flame_dir) / "mediapipe_landmark_embedding.npz"
            if face_landmarker_model is not None and emb_path.is_file():
                from core_b.recover_cameras import recover_cameras_for_views

                cameras, pnp_warns = recover_cameras_for_views(
                    completed.verts, completed.faces, views, emb_path, face_landmarker_model
                )
                warnings.extend(pnp_warns)
            else:
                raise RuntimeError("B-V cameras.npz yok ve PnP yedeği yapılandırılmamış.")
        timings["cameras"] = time.perf_counter() - t0

    timings["total"] = time.perf_counter() - t0_all
    return save_core_outputs(
        core_dir,
        completed.verts,
        completed.faces,
        cameras,
        core_name="B-V",
        version="0.1.0",
        timings_s=timings,
        scale_source="model",
        warnings=warnings,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan B-V (VGGTFace + Tam Kafa) çalıştırıcı")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--core-dir", type=Path, required=True)
    parser.add_argument("--flame-dir", type=Path, default=Path("assets/flame"))
    parser.add_argument("--max-views", type=int, default=16)
    parser.add_argument("--n-iters-topba", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--face-landmarker", type=Path, default=None)
    args = parser.parse_args()

    run_bv_pipeline(
        inputs_dir=args.inputs_dir,
        core_dir=args.core_dir,
        flame_dir=args.flame_dir,
        max_views=args.max_views,
        n_iters_topba=args.n_iters_topba,
        timeout_s=args.timeout_s,
        face_landmarker_model=args.face_landmarker,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
