"""Bulut ortamı (Colab A100/L4/T4 & Kaggle T4) otomatik smoke test aracı.

Doğrular:
- PyTorch + CUDA görünürlüğü + `sm_75` (T4) ve `sm_80` (A100) mimari desteği
- `pytorch3d`, `nvdiffrast`, `pixel3dmm`, `cv2`, `mediapipe`, `trimesh`, `fastapi` import'ları
- `--check-bv` ile: `facer`, `pycolmap`, `largesteps`, `open3d`, `sklearn` ve VGGT ağırlığı
- GPU üzerinde gerçek küçük tensör matris çarpımı + (varsa) VRAM bilgisi
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def run_smoke_test(check_bv: bool = False) -> int:
    results = {"ok": True, "checks": {}, "errors": [], "warnings": []}

    def _fail(key: str, msg: str) -> None:
        results["ok"] = False
        results["checks"][key] = f"FAIL: {msg}"
        results["errors"].append(f"{key}: {msg}")

    # 1. PyTorch ve CUDA
    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        archs = torch.cuda.get_arch_list() if hasattr(torch.cuda, "get_arch_list") else []
        info = {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": cuda_ok,
            "arch_list": archs,
        }
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            a = torch.randn((256, 256), device="cuda", dtype=torch.float16)
            _ = (a @ a).sum().item()
        else:
            results["warnings"].append("CUDA erişilemiyor (CPU ortamı).")

        missing_arches = [a for a in ("sm_75", "sm_80") if a not in archs]
        if archs and missing_arches:
            results["warnings"].append(f"Eksik CUDA mimarileri: {missing_arches}")
        results["checks"]["torch_cuda"] = info
    except Exception as exc:
        _fail("torch_cuda", str(exc))

    # 2. B-P zorunlu paketler
    bp_modules = [
        "pytorch3d",
        "nvdiffrast.torch",
        "pixel3dmm",
        "cv2",
        "scipy",
        "trimesh",
        "mediapipe",
        "fastapi",
    ]
    for mod in bp_modules:
        try:
            __import__(mod)
            results["checks"][mod] = "OK"
        except Exception as exc:
            _fail(mod, str(exc))

    # 3. B-V opsiyonel/yükseltme paketleri
    if check_bv:
        bv_modules = ["facer", "pycolmap", "largesteps", "open3d", "sklearn"]
        for mod in bv_modules:
            try:
                __import__(mod)
                results["checks"][mod] = "OK"
            except Exception as exc:
                _fail(mod, str(exc))

        repo_root = Path(__file__).resolve().parent.parent
        vggt_w = repo_root / "third_party" / "vggtface" / "pretrained_weights" / "vggt_weights.pt"
        if vggt_w.is_file():
            results["checks"]["vggt_weights"] = f"OK ({vggt_w.stat().st_size / (1024**3):.2f} GB)"
        else:
            _fail("vggt_weights", f"Ağırlık dosyası yok: {vggt_w}")

    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if results["ok"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan B bulut ortamı smoke testi")
    parser.add_argument("--check-bv", action="store_true", help="B-V (VGGTFace) bağımlılıklarını da kontrol et")
    args = parser.parse_args()
    return run_smoke_test(check_bv=args.check_bv)


if __name__ == "__main__":
    sys.exit(main())
