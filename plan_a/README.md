# Burun 3D — Fotoğraftan kişiye özgü 3D burun simülasyonu (Plan A: FLAME-fit)

Üç fotoğraftan (ön, sağ 45°, sol 45°; isteğe bağlı sağ/sol profil ve kısa video) **dokulu, tam 3D kafa** üretir.
Burun, tarayıcıda **12 araçla** milimetre ve derece cinsinden düzenlenir; öncesi/sonrası GLB ve değişiklik JSON'u dışa aktarılır.

## Hızlı başlangıç (Windows, PowerShell)

```powershell
.\scripts\setup.ps1          # venv, PyTorch (CUDA 12.6), paketler, ağırlıklar, web derlemesi
.\scripts\run_server.ps1     # http://localhost:8000
```
Tek kişi, komut satırından: `.\scripts\run_test_person.ps1 data\kisi1 kisi1` → `out\kisi1\model.glb`

### FLAME (zorunlu, lisans gereği elle indirilir)
1. https://flame.is.tue.mpg.de adresinde hesap açın, **FLAME 2023 Open** (CC-BY-4.0), **FLAME vertex masks** ve **FLAME texture space** dosyalarını indirin.
2. Zip'leri `assets/flame/` altına açın ve dönüştürün:
   ```powershell
   .\.venv\Scripts\python tools\convert_flame.py --pkl assets\flame\flame2023_Open.pkl --masks assets\flame\FLAME_masks.pkl --uv assets\flame\head_template.obj
   .\.venv\Scripts\python tools\build_regions.py
   ```
   (Dosya adları zip'e göre değişebilir. UV verilmezse xatlas ile üretilir.)
3. FLAME yokken sistem **geliştirme modeliyle** (MediaPipe canonical yüz, yalnız yüz) çalışır; bu yalnız geliştirme ve test içindir.

## Mimari

```
fotoğraflar ─► product/inputs.py (EXIF yönü, HEIC, PNG) ─► product/quality.py (F2 uyarıları, MediaPipe)
           ─► product/parsing.py (BiSeNet maskeler) ─► core_a/fit.py (FLAME oturtma + burun inceltme + iris ölçeği)
           ─► product/texture_bake.py (UV doku) ─► product/export_glb.py (GLB) ─► web/ (Three.js, 12 araç)
```
- **Oturtma:** tek şekil (β, 300 bileşen), görüş başına poz, ortak odak (EXIF). Kayıplar: iç yüz landmark'ları, yüz siluet konturu, burun siluet konturu (profilde dış kontur), şekil önseli. Burun bölgesine Laplace düzgünlüklü vertex ofsetleri.
- **Ölçek:** iris çapı 11,7 mm → model gerçek mm'de. Kaydırıcıdaki mm modelde ölçülen mm'dir (testler `tests/test_tools.py`).
- **Araçlar:** `assets/tools.json` (veri), ağırlıklar şablonda bir kez (`product/regions.py`), uygulama tarayıcıda (`web/src/tools.js`) ve Python'da (`product/tools_py.py`) birebir aynı formülle.
- **Sözleşme:** `out/<id>/inputs/`, `out/<id>/core/{mesh.npz, cameras.json, meta.json}` — Plan B çekirdeği aynı klasörü üretir (`--core-dir`).

## API
`POST /api/reconstruct` (front, right45, left45 zorunlu; right90, left90, video isteğe bağlı) → `{job_id}` ·
`GET /api/jobs/{id}` → durum, aşama, ilerleme, `elapsed_s`, uyarılar · `GET /api/jobs/{id}/model.glb` · `GET /api/health`

## Testler
```powershell
.\.venv\Scripts\python -m pytest -q
cd web; npx vitest run
```

## Lisanslar (⚠️ = ticari kullanıma kapalı, hackathon kurallarına göre işaretlenmiştir)

| Bileşen | Kullanım | Lisans |
|---|---|---|
| FLAME 2023 Open | kafa şablonu | CC-BY-4.0 |
| MediaPipe Face Landmarker, canonical face model | 478 nokta, iris, geliştirme modeli | Apache 2.0 |
| ⚠️ MediaPipe→FLAME eşlemesi (metrical-tracker `mediapipe_landmark_embedding.npz`) | landmark kaybı | Max Planck araştırma lisansı (NC) |
| ⚠️ BiSeNet face-parsing ağırlığı (`79999_iter.pth`) | yüz/burun maskeleri | kod MIT; ağırlık CelebAMask-HQ ile eğitildi (NC) |
| PyTorch, OpenCV, NumPy, SciPy, numba, FastAPI, Three.js, jsPDF, xatlas | altyapı | BSD / Apache / MIT |

## Donanım
RTX 3070 Laptop GPU 8 GB (×2), Windows 11. Ücretli API kullanılmaz; her şey yerelde, internetsiz çalışır.

## KVKK
Fotoğraflar yalnız yerel makinede işlenir, repoya girmez (`.gitignore`), etkinlik sonunda `out/` ve `data/` silinir.

## Sınırlar
Saç geometrisi modellenmez (doku olarak var); burun deliği iç geometrisi sınırlı; ışık dokuya pişmiştir; gözlük ve sakal zorlu durumlardır.
