# Kişi Fotoğraf ve Video Klasörü (`data/photos/`)

KVKK gereği gerçek kişi fotoğrafları ve videoları GitHub'a yüklenmez (`.gitignore`). Bu klasör yalnızca doğru yerleşimi göstermek içindir.

## Önerilen Yerleşim

Her kişi için bir alt klasör açıp fotoğrafları (ve varsa videoyu) içine koyun:

```text
data/photos/
├── kisi_0/
│   ├── 00_on.heic (veya 90.HEIC / 20261206_*.heic)
│   ├── 01_sag45.heic (veya 135.HEIC)
│   ├── 02_sol45.heic (veya 45.HEIC)
│   ├── 03_sag90.heic (opsiyonel, 180.HEIC)
│   ├── 04_sol90.heic (opsiyonel, 0.HEIC)
│   └── video.mp4 (opsiyonel, 5-10 sn yatay kafa çevirme)
└── kisi_1/
    └── ...
```

- **Desteklenen biçimler:** `.jpg`, `.jpeg`, `.png`, `.heic`, `.heif` (200 MP Samsung Ultra dahil) ve `.mp4`, `.mov`.
- **10+ açılı zaman damgalı çekimler:** Dosya adı şartı yoktur; `prepare_inputs_dir(..., extra_files=...)` ve V4 `texture_bake.py` gerçek ön kamerayı 3D geometriden otomatik tanır.
