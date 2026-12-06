"""Kalıcı bellek-içi B-V (VGGTFace + Pixel3DMM UV + FLAME Tam Kafa) GPU motoru.

Amaç:
- `facer` (RetinaFace + FaRL), `Pixel3DMM` UV ağı, `VGGT-1B` ağırlığı (~5 GB), `FlameModel`
  ve `BarycentricFaceMapping` nesnelerini başlangıçta **bir kez** GPU VRAM'e yükler.
- Her istekte diskten model yüklemeden (~12-22 sn sıcak!) `inputs/` -> `core/` üretir.
- `third_party/vggtface` içindeki yardımcıları `load()` anında tembel (lazy) içe aktarır;
  herhangi bir sürüm/imza uyuşmazlığında `worker.py` otomatik `run_bv_pipeline` yedeğine düşer.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    build_uv_barycentric_face_mapping,
    complete_head_from_face_mesh,
)
from core_b.contract import InputView, load_inputs_manifest, save_core_outputs
from core_b.run_bv import _load_nostril_indices, apply_vggtface_patches
from product.flame_io import FlameModel


class PersistentBVEngine:
    """Tüm B-V modellerini GPU belleğinde sıcak tutan tekil çıkarım motoru."""

    def __init__(
        self,
        *,
        flame_dir: Path | str,
        vggtface_root: Optional[Path | str] = None,
        anchors_path: Optional[Path | str] = None,
        mapping_cache_path: Optional[Path | str] = None,
        face_landmarker_model: Optional[Path | str] = None,
    ) -> None:
        self.repo_root = Path(__file__).resolve().parent.parent
        self.flame_dir = Path(flame_dir)
        self.vf_dir = (
            Path(vggtface_root)
            if vggtface_root
            else (self.repo_root / "third_party" / "vggtface")
        )
        self.anchors_path = (
            Path(anchors_path)
            if anchors_path
            else (self.repo_root / "assets" / "template" / "anchors.json")
        )
        self.mapping_cache_path = (
            Path(mapping_cache_path)
            if mapping_cache_path
            else (self.repo_root / "assets" / "template" / "bv_face_mapping.npz")
        )
        self.face_landmarker_model = face_landmarker_model

        self.loaded = False
        self.flame: Optional[FlameModel] = None
        self.mapping: Optional[BarycentricFaceMapping] = None
        self.nostril_idx: Optional[List[int]] = None

        # GPU modelleri ve üçüncü parti yardımcılar
        self._torch: Any = None
        self._cv2: Any = None
        self._pycolmap: Any = None
        self._uv_model: Any = None
        self._face_detector: Any = None
        self._face_parser: Any = None
        self._vggt_model: Any = None
        self._vf_mod: Any = None
        self._template_vertices: Optional[np.ndarray] = None
        self._template_faces: Optional[np.ndarray] = None
        self._uvs_array: Optional[np.ndarray] = None

    def load(self) -> None:
        """Tüm ağları ve FLAME şablonunu tek seferde GPU belleğine yükler."""
        if self.loaded:
            return
        if not self.vf_dir.is_dir():
            raise FileNotFoundError(f"VGGTFace klasörü bulunamadı: {self.vf_dir}")

        apply_vggtface_patches(self.vf_dir)

        import cv2
        import facer
        import pycolmap
        import torch
        import trimesh
        from pixel3dmm import env_paths
        from pixel3dmm.lightning.p3dmm_system import system as p3dmm_system

        self._torch = torch
        self._cv2 = cv2
        self._pycolmap = pycolmap

        vf_str = str(self.vf_dir)
        if vf_str not in sys.path:
            sys.path.insert(0, vf_str)
        vggt_dep = str(self.vf_dir / "third_party" / "vggt")
        if vggt_dep not in sys.path:
            sys.path.insert(0, vggt_dep)

        prev_cwd = os.getcwd()
        try:
            os.chdir(vf_str)
            import vggtface_infer as vf_mod  # type: ignore

            self._vf_mod = vf_mod
            # Gerekli çekirdek fonksiyonların varlığını doğrula
            for attr in (
                "vggt_infer",
                "generate_pixel_coordinates",
                "project_3D_points_np",
                "extract_extri_intri_from_reconstruction",
                "batch_np_matrix_to_pycolmap",
                "reconstruct_mesh_largesteps_certain_template",
            ):
                if not hasattr(vf_mod, attr):
                    raise ImportError(f"vggtface_infer içinde beklenen yardımcı yok: {attr}")

            # 1. FLAME şablonu ve eşleme
            self.flame = FlameModel.from_assets(self.flame_dir)
            self.nostril_idx = _load_nostril_indices(self.anchors_path)
            if self.mapping_cache_path.is_file():
                self.mapping = BarycentricFaceMapping.load(self.mapping_cache_path)

            # 2. VGGTFace şablonu (1372 -> 5346 vertex 1->4 alt bölme + UV)
            tmpl_mesh = trimesh.load(str(self.vf_dir / "assets" / "flame_template.ply"), process=False)
            raw_tv = np.asarray(tmpl_mesh.vertices, dtype=np.float64)
            raw_tf = np.asarray(tmpl_mesh.faces, dtype=np.int32)
            raw_uv = np.asarray(
                np.load(str(self.vf_dir / "assets" / "flame_template_uvs.npy")), dtype=np.float64
            )
            if raw_tv.shape[0] < 3000 and raw_tv.shape[0] == raw_uv.shape[0]:
                vu_sub, f_sub = trimesh.remesh.subdivide(np.column_stack([raw_tv, raw_uv]), raw_tf)
                self._template_vertices = np.asarray(vu_sub[:, :3], dtype=np.float64)
                self._uvs_array = np.asarray(vu_sub[:, 3:5], dtype=np.float64)
                self._template_faces = np.asarray(f_sub, dtype=np.int32)
            else:
                self._template_vertices = raw_tv
                self._template_faces = raw_tf
                self._uvs_array = raw_uv

            # Önbellekteki eşleme farklı bir şablon indekslemesine aitse yeniden üretmek üzere sıfırla
            if self.mapping is not None and int(self.mapping.src_face_indices.max()) >= len(self._template_faces):
                self.mapping = None

            # 3. GPU modelleri (tek sefer yüklenir!)
            import gc

            device = "cuda" if torch.cuda.is_available() else "cpu"
            print("[BV-Warm] 1/3 Pixel3DMM UV ağı yükleniyor...", flush=True)
            self._uv_model = p3dmm_system.load_from_checkpoint(
                env_paths.CKPT_UV_PRED, strict=False
            ).to(device).eval()
            print("[BV-Warm] 2/3 facer RetinaFace + FaRL yükleniyor...", flush=True)
            self._face_detector = facer.face_detector("retinaface/mobilenet", device=device)
            self._face_parser = facer.face_parser("farl/celebm/448", device=device)

            ckpt = self.vf_dir / "pretrained_weights" / "vggt_weights.pt"
            print(f"[BV-Warm] 3/3 VGGT-1B yerel ağırlıktan yükleniyor ({ckpt.name})...", flush=True)
            if ckpt.is_file():
                from vggt.models.vggt import VGGT  # type: ignore

                m = VGGT()
                sd = torch.load(str(ckpt), map_location="cpu")
                m.load_state_dict(sd)
                del sd
                gc.collect()
                self._vggt_model = m.to(device).eval()
            elif hasattr(vf_mod, "load_vggt"):
                self._vggt_model = vf_mod.load_vggt()
            elif hasattr(vf_mod, "build_vggt_model"):
                self._vggt_model = vf_mod.build_vggt_model()
            else:
                raise FileNotFoundError(f"VGGT ağırlığı bulunamadı: {ckpt}")
            print("[BV-Warm] Tüm modeller GPU belleğinde hazır!", flush=True)
        finally:
            os.chdir(prev_cwd)

        self.loaded = True

    def _crop_and_preprocess_views(
        self,
        views: Sequence[InputView],
        *,
        crop_size: int = 518,
        scale_factor: float = 1.65,
    ) -> Tuple[Dict[str, SquareCropBox], np.ndarray, np.ndarray, np.ndarray]:
        """Bellek içi sıkı baş kırpımı + Pixel3DMM UV tahmini + `facer` yüz maskesi."""
        torch = self._torch
        cv2 = self._cv2
        device = "cuda" if torch.cuda.is_available() else "cpu"
        bad_indices = {0, 1, 3, 4, 5, 8, 9, 14, 16, 17, 18}

        raw_rgbs: List[np.ndarray] = []
        bboxes: List[Optional[Tuple[float, float, float, float]]] = []

        for v in views:
            with Image.open(v.path) as im:
                rgb = np.asarray(im.convert("RGB"))
            raw_rgbs.append(rgb)
            h, w = rgb.shape[:2]
            s_det = min(1.0, 1024.0 / float(max(h, w)))
            if s_det < 1.0:
                dw, dh = max(1, int(round(w * s_det))), max(1, int(round(h * s_det)))
                rgb_det = np.asarray(
                    Image.fromarray(rgb).resize((dw, dh), resample=Image.Resampling.BILINEAR)
                )
            else:
                rgb_det = rgb

            bbox = None
            t_det = torch.from_numpy(rgb_det.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
            try:
                with torch.inference_mode():
                    faces = self._face_detector(t_det)
                rects, scores = faces.get("rects"), faces.get("scores")
                if rects is not None and len(rects) > 0:
                    bi = int(torch.argmax(scores).item()) if scores is not None else 0
                    x1, y1, x2, y2 = [float(val) / s_det for val in rects[bi].tolist()]
                    if (x2 - x1) > 20 and (y2 - y1) > 20:
                        bbox = (x1, y1, x2, y2)
            except Exception:
                bbox = None
            bboxes.append(bbox)

        norm_boxes = [
            (bb[0] / rgb.shape[1], bb[1] / rgb.shape[0], bb[2] / rgb.shape[1], bb[3] / rgb.shape[0])
            for rgb, bb in zip(raw_rgbs, bboxes)
            if bb is not None
        ]
        fallback_norm = tuple(np.median(norm_boxes, axis=0).tolist()) if norm_boxes else None

        boxes: Dict[str, SquareCropBox] = {}
        imgs_list: List[np.ndarray] = []
        uvs_list: List[np.ndarray] = []
        masks_list: List[np.ndarray] = []

        for view, rgb, bb in zip(views, raw_rgbs, bboxes):
            h, w = rgb.shape[:2]
            if bb is None and fallback_norm is not None:
                bb = (
                    fallback_norm[0] * w,
                    fallback_norm[1] * h,
                    fallback_norm[2] * w,
                    fallback_norm[3] * h,
                )
            if bb is not None:
                box = compute_head_crop_box(bb, w, h, scale_factor=scale_factor)
            else:
                side = float(min(w, h))
                box = SquareCropBox(x0=0.5 * (w - side), y0=0.5 * (h - side), side=side)
            boxes[view.image] = box

            mv518_rgb = crop_and_resize_image(rgb, box, target_size=crop_size)
            imgs_list.append(mv518_rgb.astype(np.float32) / 255.0)

            # Pixel3DMM UV tahmini (ayna topluluğu ile 512x512)
            img512_rgb = cv2.resize(
                mv518_rgb.astype(np.float32) / 255.0, (512, 512), interpolation=cv2.INTER_LINEAR
            )
            tar = torch.from_numpy(img512_rgb)[None, None].to(device)
            batch = {"tar_rgb": tar}
            batch_m = {"tar_rgb": torch.flip(tar, dims=[3])}
            with torch.inference_mode():
                out, _ = self._uv_model.net(batch)
                out_m, _ = self._uv_model.net(batch_m)
                flipped = torch.flip(out_m["uv_map"], dims=[4])
                flipped[:, :, 0] *= -1
                flipped[:, :, 0] += 2 * 0.0075
                out["uv_map"] = (out["uv_map"] + flipped) / 2
            uv_map = torch.clamp((out["uv_map"][0, 0] + 1) / 2, 0, 1)
            uv_np = uv_map.permute(1, 2, 0).detach().cpu().numpy()
            # 518x518 ızgarasına hizala (vggtface yükleyicisiyle birebir aynı)
            uv_518 = cv2.resize(uv_np, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
            uvs_list.append(uv_518)

            # facer yüz maskesi (uint8 tensor zorunlu!)
            mv_t = torch.from_numpy(mv518_rgb.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
            try:
                with torch.inference_mode():
                    det_res = self._face_detector(mv_t)
                    par_res = self._face_parser(mv_t, det_res)
                seg_probs = par_res["seg"]["logits"].softmax(dim=1)
                total = torch.zeros_like(seg_probs[0, 0])
                for ci in range(seg_probs.size(1)):
                    if ci not in bad_indices:
                        total += seg_probs[0, ci]
                mask = total.detach().cpu().numpy()
            except Exception:
                mask = np.zeros((crop_size, crop_size), dtype=np.float32)
            masks_list.append(mask)

        return (
            boxes,
            np.stack(imgs_list, axis=0),
            np.stack(uvs_list, axis=0),
            np.stack(masks_list, axis=0),
        )

    def reconstruct(
        self,
        inputs_dir: Path | str,
        core_dir: Path | str,
        *,
        max_views: int = 12,
        knn: int = 5,
        mx_reproj_error: float = 8.0,
        n_iters_topba: int = 2,
    ) -> Path:
        """Sıcak modellerle bellek-içi B-V çıkarımı yapar ve ortak sözleşme çıktısını yazar."""
        if not self.loaded:
            self.load()

        assert self.flame is not None and self._vf_mod is not None
        vf = self._vf_mod
        pycolmap = self._pycolmap
        from sklearn.neighbors import NearestNeighbors

        t0_all = time.perf_counter()
        timings: Dict[str, float] = {}
        views = load_inputs_manifest(inputs_dir, max_views=max_views)

        t0 = time.perf_counter()
        boxes, imgs, uvs, masks = self._crop_and_preprocess_views(views, crop_size=518)
        timings["crop_and_preprocess"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        data = {
            "imgs": imgs,
            "uvs": uvs,
            "masks": masks,
        }
        vggt_outputs = vf.vggt_infer(self._vggt_model, data)
        extrinsic = vggt_outputs["extrinsic"][0]
        if hasattr(extrinsic, "detach"):
            extrinsic = extrinsic.detach().cpu().numpy()
        intrinsic = vggt_outputs["intrinsic"][0]
        if hasattr(intrinsic, "detach"):
            intrinsic = intrinsic.detach().cpu().numpy()
        point_maps = vggt_outputs["point_maps"]
        if hasattr(point_maps, "detach"):
            point_maps = point_maps.detach().cpu().numpy()

        n_views, h, w, _ = imgs.shape
        track_coord = vf.generate_pixel_coordinates(h, w)[None, ...]
        face_mask_thre = float(getattr(vf, "FACE_MASK_THRE", 0.5))
        uvs_array = self._uvs_array

        pred_tracks = []
        pred_vis_scores = []
        points_3d_views = []
        for i in range(n_views):
            m_i = masks[i : i + 1]
            pm_i = point_maps[i : i + 1]
            uv_i = uvs[i : i + 1]
            sel = m_i > face_mask_thre
            valid_uvs = uv_i[sel]
            if len(valid_uvs) < knn:
                points_3d_views.append(np.zeros((len(uvs_array), 3), dtype=np.float64))
                pred_vis_scores.append(np.zeros((len(uvs_array),), dtype=np.float64))
                pred_tracks.append(np.zeros((len(uvs_array), 2), dtype=np.float64))
                continue

            valid_pts = pm_i[sel]
            valid_trk = track_coord[sel]
            nbrs = NearestNeighbors(n_neighbors=knn, algorithm="auto").fit(valid_uvs)
            dists, idxs = nbrs.kneighbors(uvs_array)
            pts_rec = valid_pts[idxs]
            w_rec = 1.0 / (dists + 1e-6)
            w_rec /= w_rec.sum(axis=1, keepdims=True)
            v_res = (w_rec[..., None] * pts_rec).sum(axis=1)
            t_res = (w_rec[..., None] * valid_trk[idxs]).sum(axis=1)
            dmax = dists.max(axis=1)
            vmask = dmax < np.percentile(dmax, 70)
            points_3d_views.append(v_res)
            pred_vis_scores.append(vmask * 1.0)
            pred_tracks.append(t_res)

        pts_stack = np.stack(points_3d_views, axis=0)
        vis_stack = np.stack(pred_vis_scores, axis=0)
        trk_stack = np.stack(pred_tracks, axis=0)

        # En düşük yeniden izdüşüm hatalı 3D başlangıç noktalarını seç
        proj_errs = []
        for i in range(n_views):
            proj_2d, _ = vf.project_3D_points_np(pts_stack[i], extrinsic, intrinsic)
            err = np.sqrt(np.sum((proj_2d - trk_stack) ** 2, axis=-1))
            proj_errs.append(np.sum(err * vis_stack, axis=0))
        proj_arr = np.stack(proj_errs, axis=0)
        best_v = np.argmin(proj_arr, axis=0)
        points_seed = pts_stack[best_v, np.arange(proj_arr.shape[1])]

        image_size = np.array([518, 518])
        track_mask = vis_stack > 0.5
        orig_extrinsic = np.asarray(extrinsic, dtype=np.float64).copy()
        orig_intrinsic = np.asarray(intrinsic, dtype=np.float64).copy()

        # VGGTFace ile birebir: iz sayısı < 100 olan aşırı profil görüşlerini BA'dan ayır
        seed_proj, _ = vf.project_3D_points_np(points_seed, orig_extrinsic, orig_intrinsic)
        seed_err = np.sqrt(np.sum((seed_proj - trk_stack) ** 2, axis=-1))
        inlier_counts = np.sum((seed_err < mx_reproj_error) & track_mask, axis=1)
        keep_mask = inlier_counts >= 100
        if int(keep_mask.sum()) < 3:
            top_idx = np.argsort(-inlier_counts)[: min(3, n_views)]
            keep_mask = np.zeros(n_views, dtype=bool)
            keep_mask[top_idx] = True

        extrinsic_cur = orig_extrinsic[keep_mask]
        intrinsic_cur = orig_intrinsic[keep_mask]
        trk_ba = trk_stack[keep_mask]
        mask_ba = track_mask[keep_mask]
        ba_options = pycolmap.BundleAdjustmentOptions()
        v_largesteps = points_seed

        for round_idx in range(max(1, int(n_iters_topba))):
            reconstruction, valid_track_mask = vf.batch_np_matrix_to_pycolmap(
                points_seed,
                extrinsic_cur,
                intrinsic_cur,
                trk_ba,
                image_size,
                masks=mask_ba,
                max_reproj_error=mx_reproj_error,
                shared_camera=False,
                camera_type="SIMPLE_PINHOLE",
            )
            pycolmap.bundle_adjustment(reconstruction, ba_options)
            pts_ba = np.array([reconstruction.points3D[pid].xyz for pid in sorted(reconstruction.points3D)])
            pts_final = np.zeros_like(points_seed)
            pts_final[valid_track_mask] = pts_ba
            v_largesteps, _ = vf.reconstruct_mesh_largesteps_certain_template(
                pts_final,
                valid_track_mask.astype(bool),
                self._template_vertices,
                self._template_faces,
                weight_laplacian=3000,
                epochs=400,
                return_loss_record=True,
            )
            if round_idx < n_iters_topba - 1:
                next_ext, next_int = vf.extract_extri_intri_from_reconstruction(reconstruction)
                if len(next_ext) != len(trk_ba):
                    break
                extrinsic_cur, intrinsic_cur = next_ext, next_int
                points_seed = v_largesteps

        exts, ints = vf.extract_extri_intri_from_reconstruction(reconstruction)
        timings["vggt_and_topba"] = time.perf_counter() - t0

        # Tam kafa tamamlama (önbellek şablon sırası kontrolü ile)
        t0 = time.perf_counter()
        need_rebuild = self.mapping is None
        if self.mapping is not None:
            # Şablon üçgen indeksleri bu alt bölme sırasıyla uyumlu mu kontrol et
            tri_chk = self._template_vertices[self._template_faces[self.mapping.src_face_indices]]
            mapped_chk = np.einsum("mi,mij->mj", self.mapping.bary_coords, tri_chk)
            from core_b.camera_utils import apply_similarity, fit_similarity_umeyama

            s_c, Q_c, T_c = fit_similarity_umeyama(
                mapped_chk, self.flame.v_template[self.mapping.flame_vertex_indices]
            )
            chk_err = np.mean(
                np.linalg.norm(
                    apply_similarity(mapped_chk, s_c, Q_c, T_c)
                    - self.flame.v_template[self.mapping.flame_vertex_indices],
                    axis=1,
                )
            ) * 1000.0
            if chk_err > 6.0:
                need_rebuild = True
        if need_rebuild:
            face_idx = self.flame.masks.get("face", np.arange(self.flame.v_template.shape[0], dtype=np.int32))
            self.mapping = build_uv_barycentric_face_mapping(
                self.flame, face_idx, self._uvs_array, self._template_vertices, self._template_faces
            )
            self.mapping.save(self.mapping_cache_path)

        completed = complete_head_from_face_mesh(
            self.flame,
            v_largesteps,
            self._template_faces,
            self.mapping,
            blend_band_m=0.018,
            n_betas=50,
            reg_lambda=5e-3,
            nostril_vertex_indices=None,
        )
        timings["complete_head"] = time.perf_counter() - t0

        # SO(3) kamera eşleme + BA dışı görüşleri Umeyama ile BA uzayına hizala
        t0 = time.perf_counter()
        full_exts, full_ints, ba_refined = align_and_match_ba_cameras(
            orig_extrinsic, orig_intrinsic, exts, ints
        )

        cameras: List[Dict[str, Any]] = []
        for i, view in enumerate(views):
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
        timings["cameras"] = time.perf_counter() - t0
        timings["total"] = time.perf_counter() - t0_all

        return save_core_outputs(
            core_dir,
            completed.verts,
            completed.faces,
            cameras,
            core_name="B-V",
            version="0.2.0-persistent",
            timings_s=timings,
            scale_source="model",
            warnings=[],
        )
