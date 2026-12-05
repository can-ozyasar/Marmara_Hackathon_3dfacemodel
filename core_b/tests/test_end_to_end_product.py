"""Uçtan uca Python testleri: gerçek FLAME 2023 Open, tam kafa tamamlama, doku, GLB ve şablon varlıkları."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from core_b.camera_utils import apply_similarity, estimate_intrinsics_from_exif
from core_b.complete_head import build_barycentric_face_mapping, complete_head_from_face_mesh
from product.export_glb import export_textured_glb
from product.flame_io import FlameModel, load_flame_pkl
from product.inputs import prepare_inputs_dir
from product.quality import check_inputs_quality
from product.texture_bake import bake_multiview_texture

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FLAME_DIR = REPO_ROOT / "assets" / "flame"
TEMPLATE_DIR = REPO_ROOT / "assets" / "template"


def test_flame_open_and_nojaw_topology_identical() -> None:
    fm = FlameModel.from_assets(FLAME_DIR)
    assert fm.v_template.shape == (5023, 3)
    assert fm.faces.shape == (9976, 3)
    assert fm.vt is not None and fm.vt.shape == (5118, 2)
    assert fm.ft is not None and fm.ft.shape == (9976, 3)
    assert "nose" in fm.masks and "face" in fm.masks

    nojaw_p = FLAME_DIR / "FLAME2023" / "flame2023_no_jaw.pkl"
    if nojaw_p.is_file():
        nojaw = load_flame_pkl(nojaw_p)
        assert np.array_equal(fm.faces, nojaw["faces"])
        assert np.allclose(fm.v_template, nojaw["v_template"], atol=1e-6)


def test_bv_full_head_completion_preserves_custom_nose() -> None:
    fm = FlameModel.from_assets(FLAME_DIR)
    anchors = json.loads((TEMPLATE_DIR / "anchors.json").read_text(encoding="utf-8"))
    nostril_idx = anchors["regions"]["nostril"]

    face_idx = np.sort(np.unique(fm.masks["face"]))
    v_remap = {int(old): new for new, old in enumerate(face_idx)}
    keep_f = np.all(np.isin(fm.faces, face_idx), axis=1)
    src_faces = np.vectorize(v_remap.get)(fm.faces[keep_f]).astype(np.int32)

    mapping = build_barycentric_face_mapping(
        fm.v_template, face_idx, fm.v_template[face_idx], src_faces
    )
    assert mapping.mean_dist_mm < 0.01

    rng = np.random.default_rng(11)
    gt_head = fm.forward(betas=rng.normal(0, 1.0, size=30).astype(np.float32))
    gt_head[fm.masks["nose"], 2] += 0.004  # +4 mm kişiye özgü burun

    # Keyfi VGGTFace ölçek ve pozu
    src_verts = apply_similarity(gt_head[face_idx], 2.8, np.eye(3), np.array([0.4, -0.2, 0.9]))
    res = complete_head_from_face_mesh(
        fm, src_verts, src_faces, mapping, blend_band_m=0.014, nostril_vertex_indices=nostril_idx
    )
    assert res.verts.shape == (5023, 3)
    assert np.all(np.isfinite(res.verts))
    assert res.interior_mean_err_mm < 0.1
    # Burun deliği koruma ağırlıkları sıfırlanmış olmalı
    assert np.all(res.blend_weights[nostril_idx] == 0.0)


def test_inputs_quality_texture_and_glb_roundtrip(tmp_path: Path) -> None:
    fm = FlameModel.from_assets(FLAME_DIR)
    W, H = 512, 640
    # Keskin desenli sentetik portre (bulanıklık uyarısı vermemeli)
    rng = np.random.default_rng(5)
    img = rng.integers(110, 200, size=(H, W, 3), dtype=np.uint8)
    src_front = tmp_path / "on.jpg"
    Image.fromarray(img).save(src_front, quality=95)

    in_dir = tmp_path / "inputs"
    entries, p_warn = prepare_inputs_dir({"front": src_front}, in_dir)
    assert len(entries) == 1 and entries[0]["image"] == "00_on.png"
    assert not p_warn

    q_warn, fatal = check_inputs_quality(in_dir, entries)
    assert not fatal
    assert not any(w["code"] in ("too_dark", "too_bright", "blurry") for w in q_warn)

    K = estimate_intrinsics_from_exif(W, H, exif_f35_mm=26.0)
    R = np.diag([1.0, -1.0, -1.0])
    t = np.array([0.0, 0.02, 0.72])
    cams = [{"image": "00_on.png", "width": W, "height": H, "K": K, "R": R, "t": t, "kind": "front"}]

    tex, cov = bake_multiview_texture(
        fm.v_template,
        fm.faces,
        fm.vt,
        fm.ft,
        cams,
        in_dir,
        tex_size=512,
        atlas_cache_path=tmp_path / "uv_512.npz",
    )
    assert tex.shape == (512, 512, 3)
    assert cov.mean() > 0.15

    glb_p = tmp_path / "person_before.glb"
    export_textured_glb(glb_p, fm.v_template, fm.faces, fm.vt, fm.ft, tex)
    raw = glb_p.read_bytes()
    magic, version, total_len = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and version == 2 and total_len == len(raw)
