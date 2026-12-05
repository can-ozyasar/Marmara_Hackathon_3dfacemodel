"""V4 doku: UV dikiş sürekliliği ve gutter (siyah texel yok) testi."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from product.flame_io import FlameModel
from product.texture_bake import bake_multiview_texture

REPO = Path(__file__).resolve().parents[2]
FLAME_DIR = REPO / "assets" / "flame"


@pytest.mark.skipif(not (FLAME_DIR / "flame_uv.npz").is_file(), reason="FLAME varlıkları yok")
def test_v4_seam_continuity_and_gutter(tmp_path):
    fm = FlameModel.from_assets(FLAME_DIR)
    W, H = 480, 640
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.stack([150 + 60 * np.sin(xx / 37.0), 120 + 40 * np.cos(yy / 23.0), 100 + rng.normal(0, 8, (H, W))], -1)
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(in_dir / "00_on.png")
    K = [[900.0, 0, W / 2], [0, 900.0, H / 2], [0, 0, 1]]
    cams = [{"image": "00_on.png", "width": W, "height": H, "K": K,
             "R": np.diag([1.0, -1.0, -1.0]).tolist(), "t": [0.0, 0.0, 0.6], "kind": "front"}]

    size = 512
    tex, cov = bake_multiview_texture(
        fm.v_template, fm.faces, fm.vt, fm.ft, cams, in_dir,
        tex_size=size, atlas_cache_path=tmp_path / "atlas.npz",
    )
    assert tex.shape == (size, size, 3)
    assert 0.1 < cov.mean() < 0.9

    # Aynı 3D vertex'i paylaşan UV dikiş çiftleri (arka kafa / boyun) yakın renkte olmalı
    v2t = {}
    for fi in range(fm.faces.shape[0]):
        for c in range(3):
            v2t.setdefault(int(fm.faces[fi, c]), set()).add(int(fm.ft[fi, c]))
    jumps = []
    for s in v2t.values():
        if len(s) < 2:
            continue
        a, b = sorted(s)[:2]
        pa = tex[int(round((1 - fm.vt[a, 1]) * (size - 1))), int(round(fm.vt[a, 0] * (size - 1)))].astype(float)
        pb = tex[int(round((1 - fm.vt[b, 1]) * (size - 1))), int(round(fm.vt[b, 0] * (size - 1)))].astype(float)
        jumps.append(np.linalg.norm(pa - pb))
    assert np.mean(jumps) < 8.0

    # Gutter: dokuda saf siyah texel kalmamalı
    assert int((tex.max(axis=-1) == 0).sum()) == 0


def test_align_and_match_ba_cameras_dropped_views():
    """BA öncesi düşen görüşler ([2, 3, 4]) başka kameraya kaymamalı ve BA uzayına taşınmalı."""
    from core_b.camera_utils import (
        align_and_match_ba_cameras,
        project_points_opencv,
        transform_camera_similarity,
    )

    rng = np.random.default_rng(42)
    n_views = 12
    orig_exts = np.zeros((n_views, 3, 4), dtype=np.float64)
    orig_ints = np.zeros((n_views, 3, 3), dtype=np.float64)

    for i in range(n_views):
        yaw = np.deg2rad(-90.0 + 15.0 * i)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        cam_c = np.array([0.45 * np.sin(yaw), 0.02 * (i - 5), 0.45 * np.cos(yaw)], dtype=np.float64)
        orig_exts[i, :3, :3] = R
        orig_exts[i, :3, 3] = -R @ cam_c
        orig_ints[i] = np.array([[620.0, 0.0, 259.0], [0.0, 620.0, 259.0], [0.0, 0.0, 1.0]])

    # Pycolmap BA sahneyi ölçekleyip ötelemiş olsun, ve [2, 3, 4] görüşleri düşürülmüş olsun
    s_true = 0.58
    Q_true = np.eye(3, dtype=np.float64)
    T_true = np.array([0.03, -0.02, 0.11], dtype=np.float64)

    kept_idx = [0, 1, 5, 6, 7, 8, 9, 10, 11]
    ba_exts = np.zeros((len(kept_idx), 3, 4), dtype=np.float64)
    ba_ints = orig_ints[kept_idx].copy()
    for k, i in enumerate(kept_idx):
        Rk, tk = transform_camera_similarity(orig_exts[i, :3, :3], orig_exts[i, :3, 3], s_true, Q_true, T_true)
        ba_exts[k, :3, :3] = Rk
        ba_exts[k, :3, 3] = tk

    full_e, full_k, refined = align_and_match_ba_cameras(orig_exts, orig_ints, ba_exts, ba_ints)
    assert refined.tolist() == [True, True, False, False, False, True, True, True, True, True, True, True]

    # Düşürülen görüşler (2, 3, 4) kendi gerçek 2D izdüşümlerini birebir korumalı!
    pts_orig = rng.uniform(-0.08, 0.08, size=(20, 3))
    pts_ba = s_true * (pts_orig @ Q_true.T) + T_true[None, :]
    for dropped_i in (2, 3, 4):
        uv_ref, _ = project_points_opencv(pts_orig, orig_ints[dropped_i], orig_exts[dropped_i, :3, :3], orig_exts[dropped_i, :3, 3])
        uv_got, _ = project_points_opencv(pts_ba, full_k[dropped_i], full_e[dropped_i, :3, :3], full_e[dropped_i, :3, 3])
        assert np.max(np.abs(uv_ref - uv_got)) < 1e-4

