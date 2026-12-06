"""Ortak Ürün Sunucusu (`product/server.py` — ortak_sozlesme.md §5.3).

Tek port (`http://localhost:8000` veya Colab cloudflared tüneli) üzerinden:
- `POST /api/reconstruct`         multipart: front, right45, left45 (zorunlu), right90, left90, video
- `GET  /api/jobs/{id}`           durum, aşama, ilerleme, `elapsed_s` (upload_done anından), uyarılar
- `GET  /api/jobs/{id}/model.glb` dokulu, düzenlenmemiş GLB (FLAME kanonik uzayı, METRE)
- `GET  /api/health`              sunucu ve çekirdek ısınma durumu
- `/assets/...`                   `assets/tools.json`, `assets/template/{anchors,regions,mirror}.json`
- `/`                             derlenmiş `web/dist` Three.js arayüzü

Çalışma modları (`--core`):
- `b-p` / `b-v`  : Yerel HTTP GPU işçisini (`http://127.0.0.1:8001/reconstruct`) çağırır
- `core-dir`     : Önceden bulutta üretilmiş bir `core/` klasörünü doku+GLB'ye bağlar (yedek akış)
- `template`     : Yerel arayüz/doku demosu için FLAME 2023 Open şablonuyla anında GLB üretir
"""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core_b.camera_utils import estimate_intrinsics_from_exif
from core_b.contract import save_core_outputs
from product.export_glb import export_textured_glb
from product.flame_io import FlameModel
from product.inputs import prepare_inputs_dir
from product.quality import check_inputs_quality
from product.scale import calibrate_scale_with_iris
from product.texture_bake import bake_multiview_texture

REPO_ROOT = Path(__file__).resolve().parent.parent

CONFIG: Dict[str, Any] = {
    "core": "b-p",
    "worker_url": "http://127.0.0.1:8001",
    "flame_dir": str(REPO_ROOT / "assets" / "flame"),
    "out_root": str(REPO_ROOT / "out"),
    "face_landmarker": None,
    "core_dir_override": None,
    "tex_size": 2048,
}

JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
FLAME_CACHE: Optional[FlameModel] = None

app = FastAPI(title="Pro Sicht 3D Burun Simülasyonu — Plan B", version="1.0.0")


def _get_flame() -> FlameModel:
    global FLAME_CACHE
    if FLAME_CACHE is None:
        FLAME_CACHE = FlameModel.from_assets(CONFIG["flame_dir"])
    return FLAME_CACHE


def _update_job(job_id: str, **kwargs: Any) -> None:
    with JOBS_LOCK:
        job = JOBS[job_id]
        job.update(kwargs)
        if job.get("status") in ("queued", "running"):
            job["elapsed_s"] = round(time.perf_counter() - job["_t0"], 2)


def _call_gpu_worker(inputs_dir: Path, core_dir: Path, mode: str) -> Dict[str, Any]:
    url = CONFIG["worker_url"].rstrip("/") + "/reconstruct"
    payload = json.dumps(
        {
            "inputs_dir": str(inputs_dir),
            "core_dir": str(core_dir),
            "mode": mode,
            "timeout_s": 480.0,
            "fallback_to_bp": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=540) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _make_template_core(inputs_dir: Path, core_dir: Path, entries: List[Dict[str, Any]]) -> None:
    """Yerel arayüz/test modu: FLAME şablonu ve yaklaşık ön/±45°/±90° kameralarla `core/` yazar."""
    fm = _get_flame()
    yaw_map = {"front": 0.0, "right45": -40.0, "left45": 40.0, "right90": -80.0, "left90": 80.0, "video": 0.0}
    cams = []
    for e in entries:
        w, h = int(e["width"]), int(e["height"])
        K = estimate_intrinsics_from_exif(w, h, exif_f35_mm=e.get("exif_f35_mm"))
        deg = yaw_map.get(e["kind"], 0.0)
        rad = np.radians(deg)
        cy, sy = np.cos(rad), np.sin(rad)
        # FLAME y yukarı -> OpenCV y aşağı + yatay yörüngeli kamera
        R_flip = np.diag([1.0, -1.0, -1.0])
        R_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        R = R_flip @ R_yaw
        t = np.array([0.0, 0.02, 0.72])
        cams.append({"image": e["image"], "width": w, "height": h, "K": K, "R": R, "t": t, "kind": e["kind"]})
    save_core_outputs(
        core_dir,
        fm.v_template,
        fm.faces,
        cams,
        core_name="B-P",
        version="template-demo",
        timings_s={"core": 0.05},
        scale_source="model",
    )


def _run_job_pipeline(
    job_id: str,
    person_dir: Path,
    slot_files: Dict[str, Path],
    video_path: Optional[Path],
    extra_files: Optional[List[Path]] = None,
) -> None:
    try:
        inputs_dir = person_dir / "inputs"
        core_dir = person_dir / "core"

        _update_job(job_id, status="running", stage="kalite", progress=0.10)
        entries, prep_warnings = prepare_inputs_dir(
            slot_files,
            inputs_dir,
            extra_files=extra_files,
            video_path=video_path,
            face_landmarker_model=CONFIG["face_landmarker"],
        )
        q_warnings, _ = check_inputs_quality(
            inputs_dir, entries, face_landmarker_model=CONFIG["face_landmarker"]
        )
        all_warnings = prep_warnings + q_warnings
        _update_job(job_id, stage="kareler", progress=0.22, warnings=all_warnings)

        # Çekirdek aşaması
        _update_job(job_id, stage="cekirdek", progress=0.35)
        mode = CONFIG["core"]
        if CONFIG.get("core_dir_override"):
            src_core = Path(CONFIG["core_dir_override"])
            if core_dir.exists():
                shutil.rmtree(core_dir)
            shutil.copytree(src_core, core_dir)
        elif mode == "template":
            _make_template_core(inputs_dir, core_dir, entries)
        else:
            res = _call_gpu_worker(inputs_dir, core_dir, mode=mode)
            if res.get("fallback_reason"):
                all_warnings.append(
                    {
                        "code": "core_fallback",
                        "image": "all",
                        "message_tr": "Güvenli yedek 3D motorla model tamamlandı.",
                    }
                )

        # Doku pişirme + iris metrik ölçek + GLB dışa aktarma
        _update_job(job_id, stage="doku", progress=0.72, warnings=all_warnings)
        fm = _get_flame()
        if fm.vt is None or fm.ft is None:
            raise RuntimeError("assets/flame/flame_uv.npz bulunamadı; UV dokusu pişirilemez.")

        mesh_npz = np.load(core_dir / "mesh.npz")
        verts = mesh_npz["verts"].astype(np.float32)
        faces = mesh_npz["faces"].astype(np.int32)
        cameras = json.loads((core_dir / "cameras.json").read_text(encoding="utf-8"))

        eye_idx = fm.masks.get("eye_region")
        verts, cameras, scale_src, _ = calibrate_scale_with_iris(
            verts,
            cameras,
            inputs_dir,
            eye_vertex_indices=eye_idx,
            face_landmarker_model=CONFIG["face_landmarker"],
        )

        tex_size = int(CONFIG["tex_size"])
        atlas_cache = Path(CONFIG["flame_dir"]) / f"uv_atlas_cache_{tex_size}.npz"
        tex_rgb, _ = bake_multiview_texture(
            verts,
            faces,
            fm.vt,
            fm.ft,
            cameras,
            inputs_dir,
            tex_size=tex_size,
            atlas_cache_path=atlas_cache,
        )

        _update_job(job_id, stage="disa_aktarma", progress=0.90)
        glb_path = person_dir / "model.glb"
        export_textured_glb(glb_path, verts, faces, fm.vt, fm.ft, tex_rgb)

        elapsed = round(time.perf_counter() - JOBS[job_id]["_t0"], 2)
        _update_job(
            job_id,
            status="done",
            stage="disa_aktarma",
            progress=1.0,
            elapsed_s=elapsed,
            warnings=all_warnings,
            scale_source=scale_src,
            model_path=str(glb_path),
        )
    except Exception as exc:
        elapsed = round(time.perf_counter() - JOBS[job_id]["_t0"], 2)
        _update_job(
            job_id,
            status="error",
            progress=1.0,
            elapsed_s=elapsed,
            error=str(exc),
        )


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    worker_ok = CONFIG["core"] == "template" or bool(CONFIG.get("core_dir_override"))
    worker_info: Dict[str, Any] = {}
    if not worker_ok:
        try:
            with urllib.request.urlopen(CONFIG["worker_url"].rstrip("/") + "/health", timeout=2) as r:
                worker_info = json.loads(r.read().decode("utf-8"))
                worker_ok = bool(worker_info.get("ready"))
        except Exception as exc:
            worker_info = {"error": str(exc)}
    return {
        "ok": True,
        "core": CONFIG["core"],
        "flame_loaded": FLAME_CACHE is not None,
        "worker_ready": worker_ok,
        "worker": worker_info,
    }


@app.post("/api/reconstruct")
async def api_reconstruct(
    front: UploadFile = File(...),
    right45: UploadFile = File(...),
    left45: UploadFile = File(...),
    right90: Optional[UploadFile] = File(None),
    left90: Optional[UploadFile] = File(None),
    bottom: Optional[UploadFile] = File(None),
    video: Optional[UploadFile] = File(None),
) -> Dict[str, str]:
    job_id = uuid.uuid4().hex[:10]
    person_dir = Path(CONFIG["out_root"]) / f"job_{job_id}"
    raw_dir = person_dir / "raw_uploads"
    raw_dir.mkdir(parents=True, exist_ok=True)

    slot_files: Dict[str, Path] = {}
    for slot, uf in (
        ("front", front),
        ("right45", right45),
        ("left45", left45),
        ("right90", right90),
        ("left90", left90),
    ):
        if uf is None or not uf.filename:
            continue
        raw_bytes = await uf.read()
        if not raw_bytes:
            continue
        suffix = Path(uf.filename or f"{slot}.jpg").suffix or ".jpg"
        dst = raw_dir / f"{slot}{suffix}"
        dst.write_bytes(raw_bytes)
        slot_files[slot] = dst

    extra_files: List[Path] = []
    if bottom is not None and bottom.filename:
        b_bytes = await bottom.read()
        if b_bytes:
            bsuf = Path(bottom.filename).suffix or ".jpg"
            bdst = raw_dir / f"bottom{bsuf}"
            bdst.write_bytes(b_bytes)
            extra_files.append(bdst)

    video_path: Optional[Path] = None
    if video is not None and video.filename:
        v_bytes = await video.read()
        if v_bytes:
            vsuf = Path(video.filename).suffix or ".mp4"
            video_path = raw_dir / f"video{vsuf}"
            video_path.write_bytes(v_bytes)

    # Süre yükleme bittiği an başlar (upload_done — ortak_sozlesme.md §5.3)
    t_upload_done = time.perf_counter()
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "kalite",
            "progress": 0.0,
            "elapsed_s": 0.0,
            "warnings": [],
            "_t0": t_upload_done,
        }

    th = threading.Thread(
        target=_run_job_pipeline,
        args=(job_id, person_dir, slot_files, video_path, extra_files),
        daemon=True,
    )
    th.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="İş bulunamadı")
        elapsed = (
            round(time.perf_counter() - job["_t0"], 2)
            if job["status"] in ("queued", "running")
            else job["elapsed_s"]
        )
        return {
            "status": job["status"],
            "stage": job["stage"],
            "progress": job["progress"],
            "elapsed_s": elapsed,
            "warnings": job["warnings"],
            "error": job.get("error"),
        }


@app.get("/api/jobs/{job_id}/model.glb")
def api_job_model(job_id: str) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") != "done" or not job.get("model_path"):
        raise HTTPException(status_code=404, detail="Model henüz hazır değil")
    return FileResponse(job["model_path"], media_type="model/gltf-binary", filename=f"{job_id}_before.glb")


def mount_static_assets() -> None:
    assets_dir = REPO_ROOT / "assets"
    if assets_dir.is_dir():
        # Yalnız ön yüz varlıklarını aç (tools.json ve template/*; flame/ ve weights/ kapalı)
        template_dir = assets_dir / "template"
        if template_dir.is_dir():
            app.mount("/assets/template", StaticFiles(directory=str(template_dir)), name="assets_template")

    @app.get("/assets/tools.json")
    def get_tools_json() -> FileResponse:
        p = REPO_ROOT / "assets" / "tools.json"
        if not p.is_file():
            raise HTTPException(status_code=404, detail="assets/tools.json bulunamadı")
        return FileResponse(str(p), media_type="application/json")

    web_dist = REPO_ROOT / "web" / "dist"
    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web_dist")


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Pro Sicht 3D Burun Simülasyonu FastAPI sunucusu")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--core", choices=["b-p", "b-v", "template"], default="b-p")
    parser.add_argument("--worker-url", default="http://127.0.0.1:8001")
    parser.add_argument("--flame-dir", default=str(REPO_ROOT / "assets" / "flame"))
    parser.add_argument("--core-dir", default=None, help="Bulutta üretilmiş hazır core/ klasörü yedeği")
    parser.add_argument("--face-landmarker", default=None)
    parser.add_argument("--tex-size", type=int, default=2048)
    args = parser.parse_args()

    CONFIG["core"] = args.core
    CONFIG["worker_url"] = args.worker_url
    CONFIG["flame_dir"] = args.flame_dir
    CONFIG["core_dir_override"] = args.core_dir
    CONFIG["face_landmarker"] = args.face_landmarker
    CONFIG["tex_size"] = args.tex_size

    # Sunucu başlangıcında FLAME şablonu ve UV atlasını ısıt
    fm = _get_flame()
    if fm.vt is not None and fm.ft is not None:
        from product.raster import build_or_load_uv_atlas_cache

        build_or_load_uv_atlas_cache(
            fm.vt, fm.ft, tex_size=args.tex_size, cache_path=Path(args.flame_dir) / f"uv_atlas_cache_{args.tex_size}.npz"
        )

    mount_static_assets()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
