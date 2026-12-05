"""Chumpy'siz FLAME 2023 Open yükleyici, doğrusal model, maskeler ve UV (`product/flame_io.py`).

Özellikler:
- `chumpy` kurulu olmadan `flame2023_Open.pkl` / `flame2023_no_jaw.pkl` / `generic_model.pkl`
  dosyalarını özel bir `Unpickler` ile güvenle açar.
- Bir kez hafif ve hızlı `flame2023_open.npz` formatına dönüştürür.
- `FLAME_masks.pkl` ve `flame_uv.npz` (`vt`, `ft`) yükler; UV'yi vertex başına eşleştirme
  veya GLB için UV-dikişli vertex çoğaltma (split-seam) yardımcısını sağlar.
- Windows ve Linux'ta (Colab/Kaggle) aynı şekilde çalışır.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


class _ChumpyStub:
    """`chumpy.ch.Ch` nesnelerini saf NumPy dizisine açmak için sahte sınıf."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.x: Any = None

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.x = state

    def to_numpy(self) -> np.ndarray:
        for key in ("x", "_x", "r", "a"):
            val = self.__dict__.get(key)
            if val is not None:
                if isinstance(val, _ChumpyStub):
                    return val.to_numpy()
                return np.asarray(val)
        raise ValueError(f"Chumpy nesnesinden dizi okunamadı: keys={list(self.__dict__.keys())}")


class _ChumpyFreeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("chumpy") or module.startswith("scipy.sparse"):
            if module.startswith("scipy.sparse"):
                return _ChumpyStub
            return _ChumpyStub
        return super().find_class(module, name)


def _unwrap_array(obj: Any, dtype: Any = None) -> np.ndarray:
    if isinstance(obj, _ChumpyStub):
        arr = obj.to_numpy()
    else:
        arr = np.asarray(obj)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def load_flame_pkl(pkl_path: Path | str) -> Dict[str, np.ndarray]:
    """FLAME `.pkl` dosyasını `chumpy` gerektirmeden açar ve temel NumPy dizilerini döner."""
    path = Path(pkl_path)
    with open(path, "rb") as f:
        raw = _ChumpyFreeUnpickler(f, encoding="latin1").load()

    if not isinstance(raw, dict):
        raise ValueError(f"Beklenmeyen FLAME pkl yapısı: {type(raw)}")

    v_template = _unwrap_array(raw["v_template"], np.float32)  # (5023, 3) metre
    faces = _unwrap_array(raw["f"], np.int32)  # (9976, 3)
    shapedirs_all = _unwrap_array(raw["shapedirs"], np.float32)  # (5023, 3, 400) -> ilk 300 şekil, son 100 ifade

    n_shape = 300 if shapedirs_all.shape[-1] >= 400 else shapedirs_all.shape[-1]
    shapedirs = shapedirs_all[:, :, :n_shape].copy()
    exprdirs = (
        shapedirs_all[:, :, n_shape:].copy()
        if shapedirs_all.shape[-1] > n_shape
        else np.zeros((v_template.shape[0], 3, 0), dtype=np.float32)
    )

    out: Dict[str, np.ndarray] = {
        "v_template": v_template,
        "faces": faces,
        "shapedirs": shapedirs,
        "exprdirs": exprdirs,
    }
    if "weights" in raw:
        out["lbs_weights"] = _unwrap_array(raw["weights"], np.float32)
    return out


def convert_flame_pkl_to_npz(pkl_path: Path | str, npz_path: Path | str) -> Path:
    """FLAME `.pkl` dosyasını hızlı yüklenen `.npz` formatına dönüştürür."""
    data = load_flame_pkl(pkl_path)
    out = Path(npz_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    return out


def load_flame_masks(masks_pkl_path: Path | str) -> Dict[str, np.ndarray]:
    """`FLAME_masks.pkl` dosyasını `{bölge_adı: int32 vertex indeksleri}` olarak yükler."""
    with open(Path(masks_pkl_path), "rb") as f:
        raw = pickle.load(f, encoding="latin1")
    return {str(k): np.asarray(v, dtype=np.int32).reshape(-1) for k, v in raw.items()}


def load_flame_uv(uv_path: Path | str) -> Tuple[np.ndarray, np.ndarray]:
    """`flame_uv.npz` dosyasından `(vt, ft)` UV koordinat ve üçgen indekslerini yükler."""
    d = np.load(Path(uv_path))
    vt = np.asarray(d["vt"], dtype=np.float32)
    ft = np.asarray(d["ft"], dtype=np.int32)
    return vt, ft


@dataclass
class FlameModel:
    """Doğrusal FLAME 2023 Open modeli (çene/boyun pozu sıfır, ifade nötr veya opsiyonel)."""

    v_template: np.ndarray  # (5023, 3) float32, metre
    faces: np.ndarray       # (9976, 3) int32
    shapedirs: np.ndarray   # (5023, 3, N_shape) float32
    exprdirs: np.ndarray    # (5023, 3, N_expr) float32
    masks: Dict[str, np.ndarray]
    vt: Optional[np.ndarray] = None  # (Vt, 2) float32, [0, 1]
    ft: Optional[np.ndarray] = None  # (9976, 3) int32

    @classmethod
    def from_assets(cls, flame_dir: Path | str) -> "FlameModel":
        fdir = Path(flame_dir)
        npz_path = fdir / "flame2023_open.npz"
        pkl_path = fdir / "flame2023_Open.pkl"
        if npz_path.is_file():
            d = np.load(npz_path)
            model_dict = {k: d[k] for k in d.files}
        elif pkl_path.is_file():
            model_dict = load_flame_pkl(pkl_path)
            convert_flame_pkl_to_npz(pkl_path, npz_path)
        else:
            raise FileNotFoundError(
                f"FLAME 2023 Open bulunamadı ({npz_path} veya {pkl_path})"
            )

        masks_path = fdir / "FLAME_masks.pkl"
        masks = load_flame_masks(masks_path) if masks_path.is_file() else {}

        uv_path = fdir / "flame_uv.npz"
        vt, ft = load_flame_uv(uv_path) if uv_path.is_file() else (None, None)

        return cls(
            v_template=model_dict["v_template"].astype(np.float32),
            faces=model_dict["faces"].astype(np.int32),
            shapedirs=model_dict["shapedirs"].astype(np.float32),
            exprdirs=model_dict["exprdirs"].astype(np.float32),
            masks=masks,
            vt=vt,
            ft=ft,
        )

    def forward(
        self,
        betas: Optional[np.ndarray] = None,
        expr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Doğrusal FLAME değerlendirmesi: `v = v_template + shapedirs @ beta + exprdirs @ psi`."""
        v = self.v_template.astype(np.float64).copy()
        if betas is not None:
            b = np.asarray(betas, dtype=np.float64).reshape(-1)
            k = min(b.shape[0], self.shapedirs.shape[2])
            if k > 0:
                v += np.tensordot(self.shapedirs[:, :, :k], b[:k], axes=([2], [0]))
        if expr is not None and self.exprdirs.shape[2] > 0:
            e = np.asarray(expr, dtype=np.float64).reshape(-1)
            k = min(e.shape[0], self.exprdirs.shape[2])
            if k > 0:
                v += np.tensordot(self.exprdirs[:, :, :k], e[:k], axes=([2], [0]))
        return v.astype(np.float32)

    def fit_shape_to_targets(
        self,
        target_indices: np.ndarray,
        target_positions: np.ndarray,
        *,
        n_betas: int = 100,
        reg_lambda: float = 1e-4,
        weights: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Hedef 3D noktalara kapalı formda regülarize FLAME şekil katsayıları (β) oturtur.

        Amaç fonksiyonu:
            min_β  || W^(1/2) (S β - (Y - V0)) ||^2 + reg_lambda * ||β||^2
        """
        idx = np.asarray(target_indices, dtype=np.int64).reshape(-1)
        Y = np.asarray(target_positions, dtype=np.float64).reshape(-1, 3)
        k = min(int(n_betas), self.shapedirs.shape[2])

        V0 = self.v_template[idx].astype(np.float64)  # (M, 3)
        S = self.shapedirs[idx, :, :k].astype(np.float64)  # (M, 3, k)
        rhs = (Y - V0).reshape(-1)  # (3M,)
        A = S.reshape(-1, k)  # (3M, k)

        if weights is not None:
            w = np.asarray(weights, dtype=np.float64).reshape(-1)
            sw = np.repeat(np.sqrt(np.maximum(w, 0.0)), 3)
            A = A * sw[:, None]
            rhs = rhs * sw

        # Normal denklemler (k <= 300 için milisaniyeler içinde kesin çözüm)
        AtA = A.T @ A + float(reg_lambda) * np.eye(k, dtype=np.float64)
        Atb = A.T @ rhs
        betas = np.linalg.solve(AtA, Atb)
        verts_fitted = self.forward(betas=betas)
        return betas.astype(np.float32), verts_fitted


def build_uv_seam_split_table(
    faces: np.ndarray,
    ft: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """glTF/Three.js için UV dikişlerini (seam) ayırır.

    FLAME'de 5023 konum vertex'i ama 5118 UV vertex'i vardır (baş arkasında UV dikişi).
    Bu fonksiyon her tekil `(v_idx, vt_idx)` çifti için yeni köşe tablosu üretir:
        - `split_to_flame_v`: (V_split,) int32 — her GLB vertex'inin orijinal 5023 FLAME indeksi
        - `split_to_vt`:      (V_split,) int32 — her GLB vertex'inin UV indeksi
        - `split_faces`:      (9976, 3) int32 — GLB üçgen indeksleri

    Kritik avantaj: Tarayıcıda `split_to_flame_v` ile 5023 FLAME vertex'indeki her
    deformasyon anında UV-dikişsiz GLB vertex'lerine yansıtılır; doku asla yırtılmaz!
    """
    f_v = np.asarray(faces, dtype=np.int32)
    f_t = np.asarray(ft, dtype=np.int32)
    if f_v.shape != f_t.shape:
        raise ValueError(f"faces {f_v.shape} ile ft {f_t.shape} şekli eşleşmiyor")

    pair_map: Dict[Tuple[int, int], int] = {}
    v_list = []
    vt_list = []
    split_faces = np.empty_like(f_v)

    for fi in range(f_v.shape[0]):
        for c in range(3):
            key = (int(f_v[fi, c]), int(f_t[fi, c]))
            nid = pair_map.get(key)
            if nid is None:
                nid = len(v_list)
                pair_map[key] = nid
                v_list.append(key[0])
                vt_list.append(key[1])
            split_faces[fi, c] = nid

    return (
        np.asarray(v_list, dtype=np.int32),
        np.asarray(vt_list, dtype=np.int32),
        split_faces,
    )
