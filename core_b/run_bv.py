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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from core_b.camera_utils import (
    SquareCropBox,
    align_and_match_ba_cameras,
    compute_head_crop_box,
    crop_and_resize_image,
    transform_camera_similarity,
    uncrop_intrinsics,
)
from core_b.complete_head import (
    BarycentricFaceMapping,
    build_barycentric_face_mapping,
    build_uv_barycentric_face_mapping,
    complete_head_from_face_mesh,
)
from core_b.contract import InputView, load_inputs_manifest, save_core_outputs
from product.flame_io import FlameModel

PATCH_MARKER = "# [PLAN_B_PATCHED_V5]"


def apply_vggtface_patches(vggtface_dir: Path | str) -> List[str]:
    """`third_party/vggtface` kaynak dosyalarına zorunlu yamaları güvenli biçimde uygular."""
    root = Path(vggtface_dir)
    applied: List[str] = []

    # 1. preprocess.py: pyfacer uint8 zorunluluğu + bbox_scale_factor + boş maske koruması
    pre_p = root / "preprocess.py"
    if pre_p.is_file():
        src = pre_p.read_text(encoding="utf-8")
        new_src = re.sub(r",?\s*bbox_scale_factor\s*=\s*1\.25", "", src)
        # farl.py unify_image_dtype() assert images.dtype == torch.uint8 gerektirir!
        new_src = new_src.replace(
            "mv_t = torch.from_numpy(mv518_rgb * 255.0).permute(2, 0, 1).unsqueeze(0).cuda()",
            "mv_t = torch.from_numpy(float01_to_u8(mv518_rgb)).permute(2, 0, 1).unsqueeze(0).cuda()",
        )
        new_src = re.sub(
            r"(\bmask\b)\s*/\s*(\bmask\.max\(\))",
            r"\1 / (float(\2) if float(\2) > 0 else 1.0)",
            new_src,
        )
        if new_src != src:
            pre_p.write_text(new_src, encoding="utf-8")
            applied.append("preprocess.py: uint8 facer fix & zero-mask guard")

    # 2. vggtface_infer.py: exact cameras + full v_largesteps + template_vertices + KNN boş görüş koruması + re-raise
    inf_p = root / "vggtface_infer.py"
    if inf_p.is_file():
        src = inf_p.read_text(encoding="utf-8")
        new_src = src
        # 2a. Boş maskeli (örn. aşırı 90° profil) tek bir görüş tüm hattı çökertmesin
        knn_line = "                nbrs = NearestNeighbors(n_neighbors=KNN, algorithm='auto').fit(valid_uvs)"
        if knn_line in new_src and "len(valid_uvs) < KNN" not in new_src:
            knn_guard = (
                "                if len(valid_uvs) < KNN:\n"
                "                    points_3d.append(np.zeros((len(uvs_array), 3), dtype=np.float64))\n"
                "                    pred_vis_scores.append(np.zeros((len(uvs_array),), dtype=np.float64))\n"
                "                    pred_tracks.append(np.zeros((len(uvs_array), 2), dtype=np.float64))\n"
                "                    continue\n"
                + knn_line
            )
            new_src = new_src.replace(knn_line, knn_guard, 1)

        # 2b/2c: Ön-BA 12 kamerayı (`_pb_orig_ext/_int`) `drop view before BA` silmeden ÖNCE sakla!
        stack_line = "            points_3d = np.stack(points_3d, axis=0)"
        if stack_line in new_src and "_pb_orig_ext =" not in new_src:
            new_src = new_src.replace(
                stack_line,
                "            _pb_orig_ext = np.asarray(extrinsic, dtype=np.float64).copy()\n"
                "            _pb_orig_int = np.asarray(intrinsic, dtype=np.float64).copy()\n"
                + stack_line,
                1,
            )

        if PATCH_MARKER not in new_src:
            # Sessiz hata yutma engeli
            if "raise  # [PLAN_B_PATCHED" not in new_src:
                new_src = re.sub(
                    r"(except\s+Exception\s+as\s+(\w+)\s*:\s*\n([ \t]+)print\([^\n]+\))",
                    r"\1\n\3raise  " + PATCH_MARKER,
                    new_src,
                )
            # Eski hook bloğunu temizleyip V5 hook'u ekle
            target_line = "o3d.io.write_triangle_mesh(largesteps_mesh_path, final_mesh_largesteps)"
            if target_line in new_src:
                new_src = re.sub(
                    r"\n                # \[PLAN_B_PATCHED[^\n]*\n                _pb_ext,[\s\S]*?template_uvs=np\.asarray\(uvs_array, dtype=np\.float64\),\n                \)",
                    "",
                    new_src,
                )
                new_src = re.sub(
                    r"\n                # \[PLAN_B_PATCHED[^\n]*\n                _pb_ext,[\s\S]*?template_faces=np\.asarray\(template_faces, dtype=np\.int32\),\n                \)",
                    "",
                    new_src,
                )
                hook = (
                    target_line
                    + f"\n                {PATCH_MARKER}\n"
                    + "                _pb_ext, _pb_int = extract_extri_intri_from_reconstruction(reconstruction)\n"
                    + "                _pb_ids = sorted(reconstruction.images)\n"
                    + "                _pb_names = [str(reconstruction.images[_iid].name) for _iid in _pb_ids]\n"
                    + "                np.savez(\n"
                    + "                    os.path.join(BASE_PATH, 'plan_b_bv_outputs.npz'),\n"
                    + "                    extrinsics=_pb_ext,\n"
                    + "                    intrinsics=_pb_int,\n"
                    + "                    ba_image_ids=np.asarray(_pb_ids, dtype=np.int64),\n"
                    + "                    ba_image_names=np.asarray(_pb_names, dtype=object),\n"
                    + "                    vggt_extrinsics=(_pb_orig_ext if '_pb_orig_ext' in locals() else np.asarray(extrinsic, dtype=np.float64)),\n"
                    + "                    vggt_intrinsics=(_pb_orig_int if '_pb_orig_int' in locals() else np.asarray(intrinsic, dtype=np.float64)),\n"
                    + "                    v_largesteps=np.asarray(v_largesteps, dtype=np.float64),\n"
                    + "                    template_vertices=np.asarray(template_vertices, dtype=np.float64),\n"
                    + "                    template_faces=np.asarray(template_faces, dtype=np.int32),\n"
                    + "                    template_uvs=np.asarray(uvs_array, dtype=np.float64),\n"
                    + "                )"
                )
                new_src = new_src.replace(target_line, hook, 1)
            else:
                new_src = f"{PATCH_MARKER}\n" + new_src

        if new_src != src:
            inf_p.write_text(new_src, encoding="utf-8")
            applied.append("vggtface_infer.py: KNN guard + plan_b_bv_outputs.npz + re-raise")

    return applied


def _stage_head_centered_crops(
    views: Sequence[InputView],
    stage_dir: Path,
    *,
    crop_size: int = 518,
    scale_factor: float = 1.65,
    face_landmarker_model: Optional[Path | str] = None,
) -> Dict[str, SquareCropBox]:
    """Her görüş için sıkı baş merkezli kare kırpım üretir ve `(x0, y0, side)` kutularını kaydeder.

    Pixel3DMM UV ağı (`uv.ckpt`) başın kadrajın ~%60-75'ini kapladığı sıkı kırpımlarda
    eğitilmiştir. Yarı-boy portre doğrudan merkezden kırpılırsa yüz ~90 px kalır ve UV tahmini
    bozulur. Bu yüzden öncelikle `facer` RetinaFace (GPU), yoksa MediaPipe ile yüz kutusu
    bulunur ve `scale_factor=1.65` ile sıkı kafa kırpımı uygulanır.
    """
    stage_dir.mkdir(parents=True, exist_ok=True)
    boxes: Dict[str, SquareCropBox] = {}

    # 1. Öncelik: facer RetinaFace (GPU, hızlı ve profillerde bile kararlı)
    facer_det = None
    torch_mod = None
    try:
        import facer
        import torch

        torch_mod = torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        facer_det = facer.face_detector("retinaface/mobilenet", device=dev)
    except Exception:
        facer_det = None

    # 2. Yedek: MediaPipe Face Landmarker
    landmarker = None
    mp_mod = None
    if facer_det is None and face_landmarker_model is not None and Path(face_landmarker_model).is_file():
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

    raw_rgbs: List[np.ndarray] = []
    detected_bboxes: List[Optional[Tuple[float, float, float, float]]] = []

    try:
        for view in views:
            with Image.open(view.path) as im:
                rgb = np.asarray(im.convert("RGB"))
            raw_rgbs.append(rgb)
            h, w = rgb.shape[:2]
            bbox: Optional[Tuple[float, float, float, float]] = None

            if facer_det is not None and torch_mod is not None:
                try:
                    # Hızlı tespit için uzun kenarı 1024'e ölçekle
                    s_det = min(1.0, 1024.0 / float(max(h, w)))
                    if s_det < 1.0:
                        dw, dh = max(1, int(round(w * s_det))), max(1, int(round(h * s_det)))
                        rgb_det = np.asarray(
                            Image.fromarray(rgb).resize((dw, dh), resample=Image.Resampling.BILINEAR)
                        )
                    else:
                        rgb_det = rgb
                    dev = "cuda" if torch_mod.cuda.is_available() else "cpu"
                    t_img = (
                        torch_mod.from_numpy(rgb_det.copy())
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dev)
                    )
                    with torch_mod.inference_mode():
                        faces = facer_det(t_img)
                    rects = faces.get("rects")
                    scores = faces.get("scores")
                    if rects is not None and len(rects) > 0:
                        best_i = int(torch_mod.argmax(scores).item()) if scores is not None else 0
                        x1, y1, x2, y2 = [float(v) / s_det for v in rects[best_i].tolist()]
                        if (x2 - x1) > 20 and (y2 - y1) > 20:
                            bbox = (x1, y1, x2, y2)
                except Exception:
                    bbox = None

            if bbox is None and landmarker is not None and mp_mod is not None:
                mp_im = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
                res = landmarker.detect(mp_im)
                if res.face_landmarks:
                    lms = res.face_landmarks[0]
                    xs = [lm.x * w for lm in lms]
                    ys = [lm.y * h for lm in lms]
                    bbox = (min(xs), min(ys), max(xs), max(ys))

            detected_bboxes.append(bbox)
    finally:
        if landmarker is not None:
            landmarker.close()
        if facer_det is not None and torch_mod is not None:
            del facer_det
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

    # Tespit edilemeyen profil fotoğrafı varsa aynı oturumun medyan yüz konumunu/boyutunu kullan
    norm_boxes = []
    for rgb, bb in zip(raw_rgbs, detected_bboxes):
        if bb is not None:
            h, w = rgb.shape[:2]
            norm_boxes.append((bb[0] / w, bb[1] / h, bb[2] / w, bb[3] / h))
    fallback_norm = tuple(np.median(norm_boxes, axis=0).tolist()) if norm_boxes else None

    for view, rgb, bb in zip(views, raw_rgbs, detected_bboxes):
        h, w = rgb.shape[:2]
        if bb is None and fallback_norm is not None:
            bb = (fallback_norm[0] * w, fallback_norm[1] * h, fallback_norm[2] * w, fallback_norm[3] * h)
        if bb is not None:
            box = compute_head_crop_box(bb, w, h, scale_factor=scale_factor)
        else:
            side = float(min(w, h))
            box = SquareCropBox(x0=0.5 * (w - side), y0=0.5 * (h - side), side=side)

        cropped = crop_and_resize_image(rgb, box, target_size=crop_size)
        Image.fromarray(cropped).save(stage_dir / view.image)
        boxes[view.image] = box
        print(
            f"[Crop] {view.image}: orig={w}x{h} -> box=({box.x0:.0f},{box.y0:.0f},side={box.side:.0f}) "
            f"detected={bb is not None}"
        )

    return boxes


def _load_nostril_indices(anchors_path: Optional[Path | str]) -> Optional[List[int]]:
    if anchors_path is None or not Path(anchors_path).is_file():
        return None
    data = json.loads(Path(anchors_path).read_text(encoding="utf-8"))
    reg = data.get("regions", {}).get("nostril")
    return [int(i) for i in reg] if isinstance(reg, list) and reg else None


def _run_vggtface_with_fallback(
    py: str,
    vf_dir: Path,
    pre_dir: Path,
    *,
    knn: int,
    mx_reproj_error: float,
    n_iters_topba: int,
    timeout_s: float,
) -> Tuple[int, Optional[str]]:
    """`vggtface_infer.py`'yi çalıştırır; 2. TopBA turu çökerse aynı `pre_dir` üstünde 1-tur ile kurtarır."""
    attempts = [max(1, int(n_iters_topba))]
    if attempts[0] > 1:
        attempts.append(1)

    last_tail = ""
    for n_it in attempts:
        proc = subprocess.run(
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
                str(n_it),
            ],
            cwd=str(vf_dir),
            timeout=max(30.0, timeout_s * 0.5),
            capture_output=True,
            text=True,
        )
        if proc.stdout:
            print(proc.stdout[-2000:], flush=True)
        if proc.returncode == 0:
            return n_it, None
        tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-25:])
        last_tail = tail
        print(f"[B-V UYARI] vggtface_infer (n_iters={n_it}) hata verdi:\n{tail}", flush=True)
    return 0, last_tail


def run_bv_pipeline(
    inputs_dir: Path | str,
    core_dir: Path | str,
    flame_dir: Path | str,
    *,
    vggtface_root: Optional[Path | str] = None,
    anchors_path: Optional[Path | str] = None,
    mapping_cache_path: Optional[Path | str] = None,
    max_views: int = 10,
    knn: int = 5,
    mx_reproj_error: float = 8.0,
    n_iters_topba: int = 2,
    timeout_s: float = 300.0,
    face_landmarker_model: Optional[Path | str] = None,
) -> Path:
    """VGGTFace + FLAME 2023 Open tam kafa tamamlama uçtan uca hattı.

    T4 (16 GB VRAM) koruması: 12-16 görüşte OOM/BA hatası olursa otomatik olarak daha az
    görüşle (önce 10, sonra 7 net fotoğraf) yeniden dener ve kesin hata nedenini raporlar.
    """
    import trimesh

    repo_root = Path(__file__).resolve().parent.parent
    vf_dir = Path(vggtface_root) if vggtface_root else (repo_root / "third_party" / "vggtface")
    if not vf_dir.is_dir():
        raise FileNotFoundError(f"VGGTFace klasörü yok: {vf_dir}. `setup_cloud.sh --with-bv` çalıştırın.")

    apply_vggtface_patches(vf_dir)

    all_views = load_inputs_manifest(inputs_dir, max_views=max_views)
    flame = FlameModel.from_assets(flame_dir)
    timings: Dict[str, float] = {}
    warnings: List[Dict[str, Any]] = []
    t0_all = time.perf_counter()

    # İlk deneme başarısız olursa (örn. 16 GB T4 VRAM OOM) görüş sayısını kademeli indir
    view_budgets = [len(all_views)]
    for cap in (10, 7):
        if len(all_views) > cap and cap not in view_budgets:
            view_budgets.append(cap)

    last_err_tail = ""
    for attempt_idx, budget in enumerate(view_budgets):
        views = all_views[:budget]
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
            used_iters, err_tail = _run_vggtface_with_fallback(
                py,
                vf_dir,
                pre_dir,
                knn=knn,
                mx_reproj_error=mx_reproj_error,
                n_iters_topba=n_iters_topba,
                timeout_s=timeout_s,
            )
            timings["infer"] = time.perf_counter() - t0
            if err_tail is not None:
                last_err_tail = err_tail
                if attempt_idx + 1 < len(view_budgets):
                    print(
                        f"[B-V Retry] {budget} görüşle başarısız -> {view_budgets[attempt_idx + 1]} görüş ile yeniden deneniyor...",
                        flush=True,
                    )
                    continue
                raise RuntimeError(
                    f"vggtface_infer.py başarısız (views={budget}):\n{last_err_tail}"
                )
            if used_iters != n_iters_topba:
                warnings.append(
                    {"code": "topba_fallback_1iter", "message_tr": f"TopBA 1 tur ile tamamlandı ({budget} görüş)."}
                )
            if budget < len(all_views):
                warnings.append(
                    {"code": "view_budget_reduced", "message_tr": f"VRAM koruması ile {budget}/{len(all_views)} görüş kullanıldı."}
                )

            bv_out_npz = pre_dir / "plan_b_bv_outputs.npz"
            ba_names: List[str] = []
            ba_ids: Optional[np.ndarray] = None
            vggt_exts: Optional[np.ndarray] = None
            vggt_ints: Optional[np.ndarray] = None
            tmpl_uvs: Optional[np.ndarray] = None
            if bv_out_npz.is_file():
                bv_data = np.load(bv_out_npz, allow_pickle=True)
                src_verts = np.asarray(bv_data["v_largesteps"], dtype=np.float64)
                tmpl_verts = np.asarray(bv_data["template_vertices"], dtype=np.float64)
                src_faces = np.asarray(bv_data["template_faces"], dtype=np.int64)
                exts = np.asarray(bv_data["extrinsics"], dtype=np.float64)
                ints = np.asarray(bv_data["intrinsics"], dtype=np.float64)
                if "template_uvs" in bv_data:
                    tmpl_uvs = np.asarray(bv_data["template_uvs"], dtype=np.float64)
                if "ba_image_names" in bv_data:
                    ba_names = [str(x) for x in bv_data["ba_image_names"].tolist()]
                if "ba_image_ids" in bv_data:
                    ba_ids = np.asarray(bv_data["ba_image_ids"], dtype=np.int64)
                if "vggt_extrinsics" in bv_data and "vggt_intrinsics" in bv_data:
                    vggt_exts = np.asarray(bv_data["vggt_extrinsics"], dtype=np.float64)
                    vggt_ints = np.asarray(bv_data["vggt_intrinsics"], dtype=np.float64)
            else:
                result_ply = pre_dir / "result.ply"
                if not result_ply.is_file():
                    raise FileNotFoundError(f"VGGTFace çıktı üretmedi: {bv_out_npz} veya {result_ply}")
                res_mesh = trimesh.load(str(result_ply), process=False)
                src_verts = np.asarray(res_mesh.vertices, dtype=np.float64)
                tmpl_verts = src_verts
                src_faces = np.asarray(res_mesh.faces, dtype=np.int64)
                exts, ints = None, None

            # Barisentrik şablon eşlemesi (UV uzayında dönme/ölçekten bağımsız kesin eşleme!)
            t0 = time.perf_counter()
            cache_p = Path(mapping_cache_path) if mapping_cache_path else (repo_root / "assets" / "template" / "bv_face_mapping.npz")
            if cache_p.is_file():
                mapping = BarycentricFaceMapping.load(cache_p)
            else:
                face_idx = flame.masks.get("face", np.arange(flame.v_template.shape[0], dtype=np.int32))
                if tmpl_uvs is not None and flame.vt is not None and flame.ft is not None:
                    mapping = build_uv_barycentric_face_mapping(
                        flame, face_idx, tmpl_uvs, tmpl_verts, src_faces
                    )
                else:
                    mapping = build_barycentric_face_mapping(
                        flame.v_template, face_idx, tmpl_verts, src_faces, max_match_dist_m=0.012
                    )
                print(
                    f"[B-V Mapping] matched={len(mapping.flame_vertex_indices)} FLAME face verts, "
                    f"mean_3d_err={mapping.mean_dist_mm:.3f}mm, max={mapping.max_dist_mm:.3f}mm"
                )
                mapping.save(cache_p)

            raw_ply_src = pre_dir / "result.ply"
            if raw_ply_src.is_file():
                Path(core_dir).mkdir(parents=True, exist_ok=True)
                (Path(core_dir) / "raw_vggtface.ply").write_bytes(raw_ply_src.read_bytes())

            completed = complete_head_from_face_mesh(
                flame,
                src_verts,
                src_faces,
                mapping,
                blend_band_m=0.018,
                n_betas=50,
                reg_lambda=5e-3,
                nostril_vertex_indices=None,
            )
            print(
                f"[B-V CompleteHead] interior_mean_err={completed.interior_mean_err_mm:.3f}mm, "
                f"sigma={completed.sigma:.4f}"
            )
            timings["complete_head"] = time.perf_counter() - t0

            # Kameralar: TopBA sonrası düşen görüşleri ön-BA kameralardan Umeyama ile BA uzayına hizala!
            t0 = time.perf_counter()
            cameras: List[Dict[str, Any]] = []
            if exts is not None and ints is not None:
                if vggt_exts is not None and vggt_ints is not None and len(vggt_exts) == len(views):
                    full_exts, full_ints, ba_refined = align_and_match_ba_cameras(
                        vggt_exts, vggt_ints, exts, ints
                    )
                    print(
                        f"[B-V Cameras] BA refined {int(ba_refined.sum())}/{len(views)} views: "
                        f"{np.nonzero(ba_refined)[0].tolist()}"
                    )
                else:
                    full_exts = np.zeros((len(views), 3, 4), dtype=np.float64)
                    full_ints = np.zeros((len(views), 3, 3), dtype=np.float64)
                    ba_refined = np.zeros(len(views), dtype=bool)
                    for k in range(min(len(views), len(exts))):
                        full_exts[k] = exts[k, :3, :4]
                        full_ints[k] = ints[k, :3, :3]
                        ba_refined[k] = True

                for i, view in enumerate(views):
                    if not ba_refined[i] and np.allclose(full_ints[i], 0.0):
                        continue
                    ext_i, int_i = full_exts[i], full_ints[i]
                    K_orig = uncrop_intrinsics(int_i, boxes[view.image], target_size=518)
                    R_new, t_new = transform_camera_similarity(
                        ext_i[:3, :3], ext_i[:3, 3], completed.sigma, completed.Q, completed.T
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
                            "ba_refined": bool(ba_refined[i]),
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
                    raise RuntimeError("B-V kameraları kaydedilemedi ve PnP yedeği yapılandırılmamış.")
            timings["cameras"] = time.perf_counter() - t0
            break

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
    parser.add_argument("--n-iters-topba", type=int, default=2)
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
