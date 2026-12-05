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
