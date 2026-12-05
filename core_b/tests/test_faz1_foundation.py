"""Faz 1 çekirdek birim testleri: kamera matematiği, sözleşme doğrulayıcı ve video kare seçici."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from core_b.camera_utils import (
    SquareCropBox,
    apply_similarity,
    compute_head_crop_box,
    crop_and_resize_image,
    estimate_intrinsics_from_exif,
    fit_similarity_umeyama,
    project_points_opencv,
    transform_camera_similarity,
    uncrop_intrinsics,
)
from core_b.contract import (
    EXPECTED_NUM_FACES,
    EXPECTED_NUM_VERTS,
    load_inputs_manifest,
    save_core_outputs,
)
from core_b.validate_contract import validate_person_dir
from product.frames import select_diverse_sharp_indices


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def test_uncrop_intrinsics_exact_projection_invariance() -> None:
    rng = np.random.default_rng(42)
    W, H = 3024, 4032
    K_orig = estimate_intrinsics_from_exif(W, H, exif_f35_mm=26.0)
    R = np.eye(3)
    t = np.array([0.02, -0.01, 0.85])

    pts = rng.uniform(-0.08, 0.08, size=(200, 3))
    uv_orig, _ = project_points_opencv(pts, K_orig, R, t)

    box = SquareCropBox(x0=420.5, y0=710.25, side=1600.0)
    target = 518
    s = target / box.side

    # Kırpım kamerası
    K_crop = np.array(
        [
            [K_orig[0, 0] * s, 0.0, (K_orig[0, 2] - box.x0) * s],
            [0.0, K_orig[1, 1] * s, (K_orig[1, 2] - box.y0) * s],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    uv_crop, _ = project_points_opencv(pts, K_crop, R, t)
    assert np.allclose(uv_crop[:, 0], (uv_orig[:, 0] - box.x0) * s, atol=1e-9)
    assert np.allclose(uv_crop[:, 1], (uv_orig[:, 1] - box.y0) * s, atol=1e-9)

    # Geri dönüşüm orijinal K ve pikselleri tam olarak vermeli
    K_recovered = uncrop_intrinsics(K_crop, box, target)
    assert np.allclose(K_recovered, K_orig, atol=1e-10)
    uv_rec, _ = project_points_opencv(pts, K_recovered, R, t)
    assert np.allclose(uv_rec, uv_orig, atol=1e-9)


def test_camera_similarity_transform_invariance() -> None:
    rng = np.random.default_rng(7)
    K = estimate_intrinsics_from_exif(1200, 1600, exif_f35_mm=28.0)
    R = _random_so3(rng)
    pts_world = rng.uniform(-0.2, 0.2, size=(150, 3))
    # Kamera önünde garanti etmek için t seç
    t = -R @ pts_world.mean(axis=0) + np.array([0.0, 0.0, 1.2])

    uv_before, depths_before = project_points_opencv(pts_world, K, R, t)
    assert np.all(depths_before > 0.1)

    sigma = 0.235
    Q = _random_so3(rng)
    T = np.array([0.14, -0.07, 0.03])

    pts_flame = apply_similarity(pts_world, sigma, Q, T)
    R_new, t_new = transform_camera_similarity(R, t, sigma, Q, T)

    # R_new hala geçerli SO(3)
    assert np.allclose(R_new.T @ R_new, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R_new), 1.0, atol=1e-12)

    # 2D izdüşüm piksel düzeyinde birebir aynı kalmalı
    uv_after, depths_after = project_points_opencv(pts_flame, K, R_new, t_new)
    assert np.allclose(uv_after, uv_before, atol=1e-9)
    assert np.allclose(depths_after, sigma * depths_before, atol=1e-10)


def test_umeyama_recovers_exact_similarity() -> None:
    rng = np.random.default_rng(99)
    src = rng.normal(size=(300, 3))
    sigma_gt = 1.73
    Q_gt = _random_so3(rng)
    T_gt = np.array([-0.25, 0.41, 0.09])
    dst = apply_similarity(src, sigma_gt, Q_gt, T_gt)

    sigma_est, Q_est, T_est = fit_similarity_umeyama(src, dst)
    assert np.isclose(sigma_est, sigma_gt, atol=1e-10)
    assert np.allclose(Q_est, Q_gt, atol=1e-10)
    assert np.allclose(T_est, T_gt, atol=1e-10)
    assert np.isclose(np.linalg.det(Q_est), 1.0, atol=1e-10)


def test_head_crop_box_and_resize() -> None:
    img = np.zeros((1000, 800, 3), dtype=np.uint8)
    img[300:600, 250:550] = (120, 180, 220)
    box = compute_head_crop_box((250, 300, 550, 600), 800, 1000, scale_factor=2.0)
    assert box.side == 600.0
    assert 0.0 <= box.x0 <= 200.0
    assert 0.0 <= box.y0 <= 400.0
    out = crop_and_resize_image(img, box, target_size=518)
    assert out.shape == (518, 518, 3)
    assert out.mean() > 0


def _make_dummy_flame_head(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """FLAME boyutlarında (5023 vertex, 9976 face) metrik (~0.24 m) kafa küresi üretir."""
    theta = rng.uniform(0, 2 * np.pi, size=EXPECTED_NUM_VERTS)
    phi = np.arccos(rng.uniform(-1, 1, size=EXPECTED_NUM_VERTS))
    verts = np.stack(
        [
            0.09 * np.sin(phi) * np.cos(theta),
            0.12 * np.cos(phi),  # ~0.24 m yükseklik
            0.10 * np.sin(phi) * np.sin(theta),
        ],
        axis=1,
    ).astype(np.float32)

    # Geçerli, sıfır olmayan alanlı üçgenler
    faces = np.zeros((EXPECTED_NUM_FACES, 3), dtype=np.int32)
    idx = np.arange(EXPECTED_NUM_FACES)
    faces[:, 0] = idx % EXPECTED_NUM_VERTS
    faces[:, 1] = (idx + 1) % EXPECTED_NUM_VERTS
    faces[:, 2] = (idx + 7) % EXPECTED_NUM_VERTS
    return verts, faces


def test_contract_save_validate_and_overlay(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    person_dir = tmp_path / "kisi_01"
    inputs_dir = person_dir / "inputs"
    core_dir = person_dir / "core"
    inputs_dir.mkdir(parents=True)

    W, H = 800, 1000
    Image.new("RGB", (W, H), color=(40, 40, 40)).save(inputs_dir / "00_on.png")
    (inputs_dir / "inputs.json").write_text(
        json.dumps(
            [{"image": "00_on.png", "width": W, "height": H, "kind": "front", "exif_f35_mm": 26.0}]
        ),
        encoding="utf-8",
    )

    views = load_inputs_manifest(inputs_dir)
    assert len(views) == 1 and views[0].kind == "front"

    verts, faces = _make_dummy_flame_head(rng)
    K = estimate_intrinsics_from_exif(W, H, exif_f35_mm=26.0)
    # FLAME y yukarı -> OpenCV kamera y aşağı, kamera +z'den kafaya bakıyor
    R = np.diag([1.0, -1.0, -1.0])
    assert np.isclose(np.linalg.det(R), 1.0)
    t = np.array([0.0, 0.0, 0.75])

    save_core_outputs(
        core_dir,
        verts,
        faces,
        [{"image": "00_on.png", "width": W, "height": H, "K": K, "R": R, "t": t, "kind": "front"}],
        core_name="B-V",
        version="0.1.0",
        timings_s={"total": 12.3},
        scale_source="model",
    )

    overlay_dir = person_dir / "overlays"
    rep = validate_person_dir(person_dir, overlay_dir=overlay_dir)
    assert rep.ok, f"Doğrulama başarısız: {rep.errors}"
    assert (overlay_dir / "overlay_00_on.png").is_file()
    assert rep.stats["views"]["00_on.png"]["in_frame_ratio"] > 0.9

    # Kırpım çözünürlüğü hatasını yakalamalı (518 != 800)
    bad_cams = json.loads((core_dir / "cameras.json").read_text(encoding="utf-8"))
    bad_cams[0]["width"] = 518
    bad_cams[0]["height"] = 518
    (core_dir / "cameras.json").write_text(json.dumps(bad_cams), encoding="utf-8")
    rep_bad = validate_person_dir(person_dir)
    assert not rep_bad.ok
    assert any("çözünürlüğü" in e for e in rep_bad.errors)

    # Milimetre ölçeği (metre yerine) hatasını yakalamalı
    np.savez(core_dir / "mesh.npz", verts=(verts * 1000.0).astype(np.float32), faces=faces)
    rep_scale = validate_person_dir(person_dir)
    assert not rep_scale.ok
    assert any("Metrik ölçek" in e for e in rep_scale.errors)


def test_video_frame_selection_diversity_and_sharpness() -> None:
    # -60°..+60° arasında 40 kare; bazı karelerde yüz yok, bazıları çok bulanık
    yaws = np.linspace(-60.0, 60.0, 40)
    sharp = np.full(40, 100.0)
    valid = np.ones(40, dtype=bool)

    # Yüzsüz kareler seçilmemeli
    valid[[3, 17, 29]] = False
    sharp[[3, 17, 29]] = 9999.0

    # Her kovada bir süper net kare olsun
    peak_indices = [1, 7, 13, 19, 24, 30, 35, 38]
    sharp[peak_indices] = 500.0

    # Aşırı bulanık kareler
    sharp[[0, 2, 10, 20]] = 5.0

    chosen = select_diverse_sharp_indices(sharp, yaws, valid, num_select=8)
    assert len(chosen) == 8
    assert all(valid[i] for i in chosen)
    # Aşırı bulanıklar seçilmemeli ve tüm açı aralığı kapsanmalı
    assert not any(i in (0, 2, 10, 20) for i in chosen)
    assert yaws[chosen[-1]] - yaws[chosen[0]] > 90.0
    # Net tepe karelerin çoğu seçilmiş olmalı
    assert len(set(chosen) & set(peak_indices)) >= 6
