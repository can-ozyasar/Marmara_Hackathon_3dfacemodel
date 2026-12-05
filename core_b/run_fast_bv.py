"""Tek sıcak süreçte B-V uçtan uca hızlı çalıştırıcı (`core_b/run_fast_bv.py`).

- `PersistentBVEngine` modelleri bir kez GPU'ya yükler (soğuk yükleme süresi ayrı raporlanır).
- Her kişi için: B-V çekirdek → V4 doku pişirme → GLB dışa aktarma; aşama süreleri yazdırılır.
- Birden fazla `--inputs-dir` verilerek sıcak (warm) hız ölçülür.

Örnek:
    python -m core_b.run_fast_bv --flame-dir assets/flame \
        --inputs-dir work/iphone_0/inputs --inputs-dir work/samsung_0/inputs --out-dir out/fast
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ENV_PY_CANDIDATES = (
    os.environ.get("HACK_ENV_PREFIX", "/opt/p3dmm") + "/bin/python",
    "/opt/p3dmm/bin/python",
)


def _ensure_gpu_env() -> None:
    """Sistem Python'u ile çağrıldıysa (facer/pixel3dmm yok) kendini /opt/p3dmm Python'unda yeniden başlatır."""
    try:
        import facer  # noqa: F401
        return
    except Exception:
        pass
    if os.environ.get("_FAST_BV_REEXEC") == "1":
        return
    for py in ENV_PY_CANDIDATES:
        if Path(py).is_file() and Path(py).resolve() != Path(sys.executable).resolve():
            print(f"[fast] facer bu Python'da yok -> {py} ile yeniden başlatılıyor", flush=True)
            env = dict(os.environ, _FAST_BV_REEXEC="1")
            repo = str(Path(__file__).resolve().parent.parent)
            env["PYTHONPATH"] = repo + os.pathsep + env.get("PYTHONPATH", "")
            os.execve(py, [py, "-m", "core_b.run_fast_bv", *sys.argv[1:]], env)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sıcak B-V + V4 doku + GLB hızlı çalıştırıcı")
    ap.add_argument("--flame-dir", type=Path, default=Path("assets/flame"))
    ap.add_argument("--inputs-dir", type=Path, action="append", required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("out/fast"))
    ap.add_argument("--tex-size", type=int, default=2048)
    ap.add_argument("--max-views", type=int, default=12)
    ap.add_argument("--n-iters-topba", type=int, default=2)
    ap.add_argument("--tag", type=str, default="v4")
    ap.add_argument(
        "--engine",
        choices=("auto", "persistent", "subprocess"),
        default="auto",
        help="auto: sıcak motoru dener, hata olursa kanıtlanmış run_bv_pipeline'a düşer",
    )
    args = ap.parse_args()
    _ensure_gpu_env()

    from product.export_glb import export_textured_glb
    from product.flame_io import FlameModel
    from product.texture_bake import bake_multiview_texture

    t0 = time.perf_counter()
    fm = FlameModel.from_assets(args.flame_dir)
    engine = None
    if args.engine in ("auto", "persistent"):
        try:
            from core_b.bv_persistent import PersistentBVEngine

            engine = PersistentBVEngine(flame_dir=args.flame_dir)
            engine.load()
        except Exception:
            if args.engine == "persistent":
                raise
            traceback.print_exc()
            print("[fast] Sıcak motor yüklenemedi -> run_bv_pipeline (subprocess) yedeği", flush=True)
            engine = None
    t_load = time.perf_counter() - t0
    print(f"[fast] model yükleme (bir kez, soğuk): {t_load:.1f}s | motor={'persistent' if engine else 'subprocess'}", flush=True)

    def run_core(in_dir: Path, core_dir: Path) -> str:
        nonlocal engine
        if engine is not None:
            try:
                engine.reconstruct(in_dir, core_dir, max_views=args.max_views, n_iters_topba=args.n_iters_topba)
                return "persistent"
            except Exception:
                if args.engine == "persistent":
                    raise
                traceback.print_exc()
                print("[fast] Sıcak motor hatası -> run_bv_pipeline yedeği", flush=True)
                engine = None
        from core_b.run_bv import run_bv_pipeline

        run_bv_pipeline(
            in_dir, core_dir, args.flame_dir,
            max_views=args.max_views, n_iters_topba=args.n_iters_topba,
        )
        return "subprocess"

    atlas = Path(args.flame_dir) / f"uv_atlas_cache_{args.tex_size}.npz"
    report: List[Dict[str, Any]] = []
    for in_dir in args.inputs_dir:
        name = in_dir.parent.name if in_dir.name == "inputs" else in_dir.name
        person_out = args.out_dir / name
        core_dir = person_out / "core"
        person_out.mkdir(parents=True, exist_ok=True)

        t_all = time.perf_counter()
        t = time.perf_counter()
        used = run_core(in_dir, core_dir)
        t_core = time.perf_counter() - t

        t = time.perf_counter()
        mesh = np.load(core_dir / "mesh.npz")
        cams = json.loads((core_dir / "cameras.json").read_text(encoding="utf-8"))
        tex, cov = bake_multiview_texture(
            mesh["verts"], mesh["faces"], fm.vt, fm.ft, cams, in_dir,
            tex_size=args.tex_size, atlas_cache_path=atlas,
        )
        t_tex = time.perf_counter() - t

        t = time.perf_counter()
        glb = person_out / f"{name}_bv_{args.tag}_before.glb"
        export_textured_glb(glb, mesh["verts"], mesh["faces"], fm.vt, fm.ft, tex)
        t_glb = time.perf_counter() - t
        total = time.perf_counter() - t_all

        row = {
            "person": name,
            "engine": used,
            "core_s": round(t_core, 2),
            "texture_s": round(t_tex, 2),
            "glb_s": round(t_glb, 2),
            "total_warm_s": round(total, 2),
            "coverage": round(float(cov.mean()), 3),
            "glb": str(glb),
        }
        report.append(row)
        print(f"[fast] {json.dumps(row, ensure_ascii=False)}", flush=True)

    (args.out_dir / "fast_report.json").write_text(
        json.dumps({"load_s": round(t_load, 2), "runs": report}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
