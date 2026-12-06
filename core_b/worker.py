"""Kalıcı Plan B GPU Çekirdek İşçisi (`127.0.0.1:8001`, `/opt/p3dmm` Python 3.9).

`product/server.py` (Colab ana Python) bu işçiye yerel HTTP ile `inputs_dir` ve `core_dir`
yollarını gönderir. İşçi GPU modellerini sıcak tutar, zaman aşımını (≤ 10 dk kırmızı çizgi)
denetler ve seçilen aday (`b-v`) başarısız olursa otomatik olarak güvenli yedeğe (`b-p`) düşer.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from core_b.run_bp import run_bp_pipeline
from core_b.run_bv import run_bv_pipeline
from core_b.validate_contract import validate_person_dir

app = FastAPI(title="Plan B GPU Core Worker", version="0.1.0")

STATE: Dict[str, Any] = {
    "default_mode": "b-p",
    "flame_dir": "assets/flame",
    "face_landmarker": None,
    "ready": False,
    "preloaded": False,
    "bv_engine": None,
    "gpu": "unknown",
}


class ReconstructRequest(BaseModel):
    inputs_dir: str
    core_dir: str
    mode: Optional[str] = None  # "b-p" | "b-v"
    timeout_s: float = 480.0
    fallback_to_bp: bool = True


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "ready": STATE["ready"],
        "preloaded": STATE["preloaded"],
        "default_mode": STATE["default_mode"],
        "gpu": STATE["gpu"],
    }


@app.post("/reconstruct")
def reconstruct(req: ReconstructRequest) -> Dict[str, Any]:
    mode = (req.mode or STATE["default_mode"]).lower()
    if mode not in ("b-p", "b-v"):
        raise HTTPException(status_code=400, detail=f"Geçersiz mod: {mode}")

    t0 = time.perf_counter()
    used_mode = mode
    fallback_reason: Optional[str] = None

    try:
        if mode == "b-v":
            try:
                engine = STATE.get("bv_engine")
                if engine is not None and engine.loaded:
                    try:
                        engine.reconstruct(
                            inputs_dir=req.inputs_dir,
                            core_dir=req.core_dir,
                            max_views=10,
                            n_iters_topba=2,
                        )
                    except Exception:
                        # Kalıcı motorda beklenmedik bir durum olursa alt süreç B-V'ye geç
                        run_bv_pipeline(
                            inputs_dir=req.inputs_dir,
                            core_dir=req.core_dir,
                            flame_dir=STATE["flame_dir"],
                            max_views=10,
                            timeout_s=min(req.timeout_s, 300.0),
                            face_landmarker_model=STATE["face_landmarker"],
                        )
                else:
                    run_bv_pipeline(
                        inputs_dir=req.inputs_dir,
                        core_dir=req.core_dir,
                        flame_dir=STATE["flame_dir"],
                        max_views=10,
                        timeout_s=min(req.timeout_s, 300.0),
                        face_landmarker_model=STATE["face_landmarker"],
                    )
            except Exception as bv_err:
                if not req.fallback_to_bp:
                    raise
                fallback_reason = str(bv_err)
                used_mode = "b-p"
                remaining = max(60.0, req.timeout_s - (time.perf_counter() - t0))
                run_bp_pipeline(
                    inputs_dir=req.inputs_dir,
                    core_dir=req.core_dir,
                    flame_dir=STATE["flame_dir"],
                    timeout_s=remaining,
                    face_landmarker_model=STATE["face_landmarker"],
                )
        else:
            run_bp_pipeline(
                inputs_dir=req.inputs_dir,
                core_dir=req.core_dir,
                flame_dir=STATE["flame_dir"],
                timeout_s=req.timeout_s,
                face_landmarker_model=STATE["face_landmarker"],
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Çekirdek hatası ({used_mode}): {exc}")
    finally:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Çıktıyı ürün katmanına vermeden önce otomatik sözleşme kapısından geçir
    person_dir = Path(req.core_dir).parent
    rep = validate_person_dir(person_dir)
    if not rep.ok:
        raise HTTPException(
            status_code=500,
            detail=f"Sözleşme doğrulaması başarısız ({used_mode}): {rep.errors}",
        )

    return {
        "ok": True,
        "core_used": used_mode,
        "fallback_reason": fallback_reason,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "warnings": rep.warnings,
    }


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Plan B kalıcı GPU çekirdek işçisi")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--mode", choices=["b-p", "b-v"], default="b-p")
    parser.add_argument("--flame-dir", default="assets/flame")
    parser.add_argument("--face-landmarker", default=None)
    parser.add_argument("--preload", action="store_true", help="B-V modellerini başlangıçta GPU belleğine yükle")
    args = parser.parse_args()

    STATE["default_mode"] = args.mode
    STATE["flame_dir"] = args.flame_dir
    STATE["face_landmarker"] = args.face_landmarker

    try:
        import torch

        if torch.cuda.is_available():
            STATE["gpu"] = torch.cuda.get_device_name(0)
        else:
            STATE["gpu"] = "cpu"
    except Exception:
        STATE["gpu"] = "no-torch"

    if args.preload and args.mode == "b-v":
        try:
            from core_b.bv_persistent import PersistentBVEngine

            eng = PersistentBVEngine(
                flame_dir=args.flame_dir,
                face_landmarker_model=args.face_landmarker,
            )
            eng.load()
            STATE["bv_engine"] = eng
            STATE["preloaded"] = True
        except Exception as exc:
            print(f"[Worker UYARI] Kalıcı B-V ön yükleme başarısız, alt süreç moduna düşüldü: {exc}")
            STATE["preloaded"] = False

    STATE["ready"] = True
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
