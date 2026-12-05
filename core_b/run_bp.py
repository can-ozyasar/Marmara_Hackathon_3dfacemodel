"""B-P (Pixel3DMM çoklu fotoğraf) uçtan uca çalıştırıcı (`plan_b_pixel3dmm.md` §4.1).

Kullanım:
    micromamba run -p /opt/p3dmm python -m core_b.run_bp \
        --inputs-dir out/kisi_01/inputs \
        --core-dir out/kisi_01/core \
        --flame-dir assets/flame
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

from core_b.contract import load_inputs_manifest
from core_b.p3dmm_to_contract import convert_p3dmm_to_contract, find_latest_tracking_dir


def _run_step(cmd: List[str], cwd: Path, env: Dict[str, str], timeout_s: float) -> float:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        timeout=timeout_s,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Komut hata koduyla sonlandı ({proc.returncode}): {' '.join(cmd)}")
    return dt


def run_bp_pipeline(
    inputs_dir: Path | str,
    core_dir: Path | str,
    flame_dir: Path | str,
    *,
    p3dmm_root: Optional[Path | str] = None,
    iters: int = 100,
    global_iters: int = 1500,
    use_compile: bool = False,
    timeout_s: float = 480.0,
    face_landmarker_model: Optional[Path | str] = None,
) -> Path:
    """Pixel3DMM çoklu fotoğraf hattını zaman aşımlı çalıştırıp sözleşme çıktısı üretir."""
    repo_root = Path(__file__).resolve().parent.parent
    p3_dir = Path(p3dmm_root) if p3dmm_root else (repo_root / "third_party" / "pixel3dmm")
    if not p3_dir.is_dir():
        raise FileNotFoundError(f"Pixel3DMM klasörü yok: {p3_dir}. Önce setup_cloud.sh çalıştırın.")

    views = load_inputs_manifest(inputs_dir)
    if not views:
        raise ValueError(f"Girdi görüntüsü yok: {inputs_dir}")

    timings: Dict[str, float] = {}
    t_total_start = time.perf_counter()
    deadline = t_total_start + float(timeout_s)

    def _remaining() -> float:
        rem = deadline - time.perf_counter()
        if rem <= 5.0:
            raise TimeoutError(f"B-P zaman aşımına uğradı ({timeout_s}s sınırı)")
        return rem

    env = os.environ.copy()
    env["COMPILE"] = "True" if use_compile else "False"

    # Pixel3DMM tracking çıktı kökü (~/.config/pixel3dmm/.env içinden oku)
    tracking_root = Path(env.get("PIXEL3DMM_TRACKING_OUTPUT", "/content/p3dmm_work/tracking_output"))
    env_file = Path.home() / ".config" / "pixel3dmm" / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("PIXEL3DMM_TRACKING_OUTPUT="):
                tracking_root = Path(line.split("=", 1)[1].strip())

    # Geçici temiz klasör: yalnız PNG görüntüleri (ad sırası korunur)
    video_name = f"hack_{Path(inputs_dir).parent.name}_{int(time.time())}"
    with tempfile.TemporaryDirectory(prefix=f"{video_name}_") as tmp:
        staged_dir = Path(tmp) / video_name
        staged_dir.mkdir(parents=True)
        for v in views:
            shutil.copy2(v.path, staged_dir / v.image)

        py = sys.executable
        timings["preprocess"] = _run_step(
            [py, "scripts/run_preprocessing.py", "--video_or_images_path", str(staged_dir)],
            p3_dir,
            env,
            _remaining(),
        )
        timings["infer_normals"] = _run_step(
            [py, "scripts/network_inference.py", "model.prediction_type=normals", f"video_name={video_name}"],
            p3_dir,
            env,
            _remaining(),
        )
        timings["infer_uv"] = _run_step(
            [py, "scripts/network_inference.py", "model.prediction_type=uv_map", f"video_name={video_name}"],
            p3_dir,
            env,
            _remaining(),
        )
        timings["track"] = _run_step(
            [
                py,
                "scripts/track.py",
                f"video_name={video_name}",
                f"iters={int(iters)}",
                f"global_iters={int(global_iters)}",
                "include_neck=False",
                "w_exp=0.1",
                "use_mouth_lmk=False",
                "w_shape=0.01",
                "w_shape_general=0.001",
                "normal_super=2000.0",
                "sil_super=1000.0",
                "use_flame2023=True",
                "ignore_mica=True",
                "is_discontinuous=True",
                "save_meshes=True",
            ],
            p3_dir,
            env,
            _remaining(),
        )

    t_conv = time.perf_counter()
    tracking_dir = find_latest_tracking_dir(tracking_root, video_name)
    out = convert_p3dmm_to_contract(
        inputs_dir=inputs_dir,
        tracking_dir=tracking_dir,
        core_dir=core_dir,
        flame_dir=flame_dir,
        timings_s=timings,
        face_landmarker_model=face_landmarker_model,
    )
    timings["convert"] = time.perf_counter() - t_conv
    timings["total"] = time.perf_counter() - t_total_start

    # Güncel toplam süreyi meta.json'a yaz
    import json

    meta_p = out / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["timings_s"] = {k: round(v, 4) for k, v in timings.items()}
    meta_p.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan B-P (Pixel3DMM) çalıştırıcı")
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--core-dir", type=Path, required=True)
    parser.add_argument("--flame-dir", type=Path, default=Path("assets/flame"))
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--global-iters", type=int, default=1500)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=480.0)
    parser.add_argument("--face-landmarker", type=Path, default=None)
    args = parser.parse_args()

    run_bp_pipeline(
        inputs_dir=args.inputs_dir,
        core_dir=args.core_dir,
        flame_dir=args.flame_dir,
        iters=args.iters,
        global_iters=args.global_iters,
        use_compile=args.compile,
        timeout_s=args.timeout_s,
        face_landmarker_model=args.face_landmarker,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
