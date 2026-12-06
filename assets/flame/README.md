# FLAME Şablon Klasörü (`assets/flame/`)

Bu klasör GitHub'da **yer tutucu** olarak tutulur. MPI-IS FLAME lisans kuralları (kamuya açık repoda yeniden dağıtım yasağı) ve dosya boyutları nedeniyle `.pkl`/`.npz` dosyaları Git'e eklenmez (`.gitignore`).

## Bu Klasöre Kopyalanacak Dosyalar

```text
assets/flame/
├── flame2023_open.npz                  # FLAME 2023 Open (CC-BY 4.0) — chumpy'siz npz
├── flame_uv.npz                        # UV topolojisi (vt: 5118x2, ft: 9976x3 — sentetik albedo YOK)
├── FLAME_masks.pkl                     # Bölge maskeleri (face, nose, eye_region, left/right_eyeball...)
├── mediapipe_landmark_embedding.npz    # MediaPipe 105-landmark barisentrik eşlemesi
├── FLAME2020/
│   └── generic_model.pkl               # Pixel3DMM / MICA uyumluluğu için (NC ⚠️)
└── FLAME2023/
    └── flame2023_no_jaw.pkl            # Pixel3DMM uyumluluğu için (NC ⚠️)
```

> **Hızlı kurulum:** `out/flame_only.zip` (veya Kaggle `hack-assets-dataset/weights/flame/`) içeriğini doğrudan `assets/flame/` içine açmanız yeterlidir.
