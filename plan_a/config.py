"""Proje genelinde yollar ve sabitler. Tüm modüller yolları buradan alır."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
WEIGHTS = ASSETS / "weights"
FLAME_DIR = ASSETS / "flame"
TEMPLATE_DIR = ASSETS / "template"
OUT_DIR = ROOT / "out"
WEB_DIST = ROOT / "web" / "dist"
CACHE = ROOT / ".cache"

# Önbellekler proje klasöründe (kullanıcı klasörü yolunda ASCII olmayan "İ" var).
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
os.environ.setdefault("HF_HOME", str(CACHE / "hf"))

# Kafa modeli: önce gerçek FLAME (tools/convert_flame.py üretir), yoksa geliştirme modeli.
FLAME_MODEL = FLAME_DIR / "head_model.npz"
DEV_MODEL = TEMPLATE_DIR / "dev_head_model.npz"

FACE_LANDMARKER = WEIGHTS / "face_landmarker.task"
BISENET_WEIGHTS = WEIGHTS / "79999_iter.pth"

# Girdi PNG'lerinin en uzun kenarı (piksel). cameras.json bu çözünürlüğe göre yazılır.
INPUT_MAX_SIDE = 2048
# Doku çözünürlüğü
TEXTURE_SIZE = 2048
# İris çapı (mm), metrik ölçek için
IRIS_DIAMETER_M = 0.0117
# Oturtma küçük tensörlerle yüzlerce adım: GPU başlatma gecikmesi yüzünden CPU daha hızlı çıktı (docs/benchmark.md)
FIT_DEVICE = os.environ.get("BURUN3D_FIT_DEVICE", "cpu")
# EXIF yoksa varsayılan 35 mm eşdeğer odak (telefon ana kamerası)
DEFAULT_F35_MM = 26.0

# Sağ/sol tanımı (docs/decisions.md). "viewer" (varsayılan): "sağ 45" = yüzün SAĞ tarafı görünüyor, yani kişi başını
# kendi soluna çevirmiş (klinik fotoğraf alışkanlığı; düzenleyicideki "Sağ profil" görünümü de böyle).
# "subject": "sağ 45" = kişi başını kendi sağına çevirmiş.
# Poz verinin kendisinden kestirildiği için bu ayar yalnız uyarı (left_right_swapped) için kullanılır.
RIGHT_CONVENTION = os.environ.get("BURUN_RIGHT_CONVENTION", "viewer")

# Artık fotoğraf sayısı sınırlı değil: 3 zorunlu (front/right45/left45) + istenen kadar isteğe bağlı görüş.
# back_right45/back_left45/back/top/bottom yeni eklendi (2026-12-06); henüz gerçek fotoğrafla doğrulanmadı
# (docs/benchmark.md §11). Yüz noktası bulunamayan bu görüşlerde poz yalnız siluetle kestirilir (core_a/fit.py).
VIEW_KINDS = ["front", "right45", "left45", "right90", "left90",
              "back_right45", "back_left45", "back", "top", "bottom"]
VIEW_FILES = {
    "front": "00_on.png",
    "right45": "01_sag45.png",
    "left45": "02_sol45.png",
    "right90": "03_sag90.png",
    "left90": "04_sol90.png",
    "back_right45": "05_arka_sag45.png",
    "back_left45": "06_arka_sol45.png",
    "back": "07_arka.png",
    "top": "08_ust.png",
    "bottom": "09_alt.png",
}
# Etiketin beklenen yaw değeri (derece, kişinin kendi sağına dönüşü pozitif). top/bottom yaw değil pitch'le
# tanımlanır (core_a/fit._PITCH_MAG); burada yoklar.
EXPECTED_YAW = {"front": 0, "right45": 45, "left45": -45, "right90": 90, "left90": -90,
                "back_right45": 135, "back_left45": -135, "back": 180}


def head_model_path() -> Path:
    if FLAME_MODEL.exists():
        return FLAME_MODEL
    if DEV_MODEL.exists():
        return DEV_MODEL
    raise FileNotFoundError(
        "Kafa modeli yok. FLAME için: python tools/convert_flame.py ... "
        "Geliştirme modeli için: python tools/make_dev_model.py"
    )
