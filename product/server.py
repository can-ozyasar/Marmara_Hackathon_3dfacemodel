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
import io
import json
import shutil
import tempfile
import threading
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from core_b.camera_utils import estimate_intrinsics_from_exif
from core_b.contract import save_core_outputs
from product.export_glb import export_textured_glb
from product.flame_io import FlameModel, build_uv_seam_split_table
from product.inputs import prepare_inputs_dir
from product.quality import check_inputs_quality
from product.scale import calibrate_scale_with_iris
from product.texture_bake import bake_multiview_texture

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

STAGE_TR = {
    "kalite": "Fotoğraflar kontrol ediliyor...",
    "kareler": "Video kareleri seçiliyor...",
    "cekirdek": "3D kafa geometrisi hesaplanıyor...",
    "doku": "Fotoğraflardan 2048² ten dokusu giydiriliyor...",
    "disa_aktarma": "3D model hazırlanıyor...",
}


def _normalize_warnings(warns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for w in warns or []:
        item = dict(w)
        item.setdefault("image", "all")
        item.setdefault("blocking", bool(item.get("fatal", False)))
        out.append(item)
    return out


def _write_mesh_json_and_texture(
    person_dir: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    vt: np.ndarray,
    ft: np.ndarray,
    tex_rgb: np.ndarray,
) -> Tuple[Path, Path]:
    v_map, vt_map, split_faces = build_uv_seam_split_table(
        np.asarray(faces, dtype=np.int32), np.asarray(ft, dtype=np.int32)
    )
    uv_raw = np.asarray(vt, dtype=np.float32)
    uv_img = np.empty((len(vt_map), 2), dtype=np.float32)
    uv_img[:, 0] = uv_raw[vt_map, 0]
    uv_img[:, 1] = 1.0 - uv_raw[vt_map, 1]

    mesh_json_path = person_dir / "mesh.json"
    mesh_payload = {
        "verts": np.round(np.asarray(verts, dtype=np.float32).reshape(-1), 6).tolist(),
        "vmapping": v_map.astype(int).tolist(),
        "uv": np.round(uv_img.reshape(-1), 6).tolist(),
        "faces": split_faces.astype(int).reshape(-1).tolist(),
    }
    mesh_json_path.write_text(json.dumps(mesh_payload, separators=(",", ":")), encoding="utf-8")

    tex_path = person_dir / "texture.png"
    Image.fromarray(np.asarray(tex_rgb, dtype=np.uint8)).save(
        tex_path, format="PNG", compress_level=3
    )
    return mesh_json_path, tex_path


def _build_obj_zip(person_dir: Path) -> Path:
    zip_path = person_dir / "model_obj.zip"
    if zip_path.is_file():
        return zip_path
    mesh_p = person_dir / "mesh.json"
    tex_p = person_dir / "texture.png"
    if not mesh_p.is_file() or not tex_p.is_file():
        raise HTTPException(status_code=404, detail="OBJ üretmek için mesh/doku bulunamadı")
    d = json.loads(mesh_p.read_text(encoding="utf-8"))
    verts = np.asarray(d["verts"], dtype=np.float32).reshape(-1, 3)
    vmap = np.asarray(d["vmapping"], dtype=np.int32)
    uv = np.asarray(d["uv"], dtype=np.float32).reshape(-1, 2)
    faces = np.asarray(d["faces"], dtype=np.int32).reshape(-1, 3)

    obj_lines = ["mtllib model.mtl", "usemtl skin"]
    for x, y, z in verts:
        obj_lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    for u, v in uv:
        obj_lines.append(f"vt {u:.6f} {1.0 - v:.6f}")
    for a, b, c in faces:
        va, vb, vc = int(vmap[a]) + 1, int(vmap[b]) + 1, int(vmap[c]) + 1
        obj_lines.append(f"f {va}/{a+1} {vb}/{b+1} {vc}/{c+1}")

    mtl = "newmtl skin\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nmap_Kd texture.png\n"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model.obj", "\n".join(obj_lines) + "\n")
        zf.writestr("model.mtl", mtl)
        zf.write(tex_p, arcname="texture.png")
    return zip_path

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
    with _LOCAL_OPENER.open(req, timeout=540) as resp:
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
        mesh_json_path, tex_path = _write_mesh_json_and_texture(
            person_dir, verts, faces, fm.vt, fm.ft, tex_rgb
        )

        core_meta = {}
        meta_p = core_dir / "meta.json"
        if meta_p.is_file():
            try:
                core_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                core_meta = {}

        elapsed = round(time.perf_counter() - JOBS[job_id]["_t0"], 2)
        _update_job(
            job_id,
            status="done",
            stage="disa_aktarma",
            progress=1.0,
            elapsed_s=elapsed,
            warnings=_normalize_warnings(all_warnings),
            scale_source=scale_src,
            model_path=str(glb_path),
            mesh_json_path=str(mesh_json_path),
            texture_path=str(tex_path),
            person_dir=str(person_dir),
            meta={
                "core": core_meta.get("core", CONFIG["core"]),
                "model": "FLAME 2023 Open + VGGTFace V4.2",
                "timings_s": core_meta.get("timings_s", {"total": elapsed}),
                "views": [{"name": e["image"], "kind": e["kind"]} for e in entries],
            },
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
            with _LOCAL_OPENER.open(CONFIG["worker_url"].rstrip("/") + "/health", timeout=2) as r:
                worker_info = json.loads(r.read().decode("utf-8"))
                worker_ok = bool(worker_info.get("ready"))
        except Exception as exc:
            worker_info = {"error": str(exc)}
    with JOBS_LOCK:
        queued = sum(1 for j in JOBS.values() if j.get("status") in ("queued", "running"))
    return {
        "ok": True,
        "ready": worker_ok,
        "queued": queued,
        "core": CONFIG["core"],
        "flame_loaded": FLAME_CACHE is not None,
        "worker_ready": worker_ok,
        "worker": worker_info,
    }


@app.get("/api/template")
def api_template() -> FileResponse:
    p = REPO_ROOT / "assets" / "template" / "arayuz_template.json"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="assets/template/arayuz_template.json bulunamadı")
    return FileResponse(str(p), media_type="application/json")


@app.post("/api/check")
async def api_check(
    kind: str = Form(...),
    image: UploadFile = File(...),
) -> Dict[str, Any]:
    raw = await image.read()
    if not raw:
        return {
            "ok": False,
            "warnings": [{"code": "empty", "image": kind, "message_tr": "Boş dosya seçildi.", "blocking": True}],
        }
    with tempfile.TemporaryDirectory(prefix="chk_") as td:
        td_p = Path(td)
        suf = Path(image.filename or f"{kind}.jpg").suffix or ".jpg"
        src = td_p / f"src{suf}"
        src.write_bytes(raw)
        try:
            if kind in ("front", "right45", "left45", "right90", "left90"):
                entries, p_warn = prepare_inputs_dir({kind: src}, td_p / "in", max_side_px=1024)
            else:
                entries, p_warn = prepare_inputs_dir({}, td_p / "in", extra_files=[src], max_side_px=1024)
            q_warn, fatal = check_inputs_quality(td_p / "in", entries)
            warns = _normalize_warnings(p_warn + q_warn)
            return {"ok": not fatal, "warnings": warns}
        except Exception as exc:
            return {
                "ok": False,
                "warnings": [
                    {
                        "code": "decode_error",
                        "image": image.filename or kind,
                        "message_tr": f"Fotoğraf okunamadı ({exc}).",
                        "blocking": True,
                    }
                ],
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
        stg = str(job.get("stage", "kalite"))
        return {
            "id": job_id,
            "status": job["status"],
            "stage": stg,
            "stage_tr": STAGE_TR.get(stg, stg),
            "progress": job["progress"],
            "elapsed_s": elapsed,
            "warnings": _normalize_warnings(job.get("warnings", [])),
            "error": job.get("error"),
            "meta": job.get("meta"),
        }


@app.delete("/api/jobs/{job_id}")
def api_job_delete(job_id: str) -> Dict[str, bool]:
    with JOBS_LOCK:
        job = JOBS.pop(job_id, None)
    if job and job.get("person_dir"):
        shutil.rmtree(Path(job["person_dir"]), ignore_errors=True)
    else:
        p = Path(CONFIG["out_root"]) / f"job_{job_id}"
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
    return {"ok": True}


@app.get("/api/jobs/{job_id}/model.glb")
def api_job_model(job_id: str) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") != "done" or not job.get("model_path"):
        raise HTTPException(status_code=404, detail="Model henüz hazır değil")
    return FileResponse(job["model_path"], media_type="model/gltf-binary", filename=f"{job_id}_before.glb")


@app.get("/api/jobs/{job_id}/mesh.json")
def api_job_mesh_json(job_id: str) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") != "done" or not job.get("mesh_json_path"):
        raise HTTPException(status_code=404, detail="Mesh henüz hazır değil")
    return FileResponse(job["mesh_json_path"], media_type="application/json")


@app.get("/api/jobs/{job_id}/texture.png")
def api_job_texture(job_id: str) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") != "done" or not job.get("texture_path"):
        raise HTTPException(status_code=404, detail="Doku henüz hazır değil")
    return FileResponse(job["texture_path"], media_type="image/png")


@app.get("/api/jobs/{job_id}/model_obj.zip")
def api_job_obj_zip(job_id: str) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None or job.get("status") != "done" or not job.get("person_dir"):
        raise HTTPException(status_code=404, detail="Model henüz hazır değil")
    zp = _build_obj_zip(Path(job["person_dir"]))
    return FileResponse(str(zp), media_type="application/zip", filename=f"{job_id}_obj.zip")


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
