# PROJE BAĞLAMI — Plan B (Marmara Bölgesi Yapay Zekâ Hackathonu / Pro Sicht)

- **Takım Kodu:** `43AM9Q` · **Dal:** `core-b` · **Kod Dondurma:** 6 Aralık 2026, `12:30` · **Teslim:** `13:00` (`hackathon.prosicht.com`)
- **Ana Görev:** 3 zorunlu telefon fotoğrafı (ön, sağ çapraz ~45°, sol çapraz ~45°) + opsiyonel ±90° profil + opsiyonel 5–10 sn video → kişiye özgü, **dokulu ve tam 3D** FLAME kafa (GLB) → burun düzenleme (mm/derece) → öncesi/sonrası karşılaştırma.
- **Plan B'nin Sorumluluğu (Tam Bağımsız Uçtan Uca):** Hem yüksek doğruluklu 3D yüz/kafa çekirdeği (`core_b/`: **B-P** Pixel3DMM + **B-V** VGGTFace + tam kafa tamamlama + kalıcı GPU işçisi + bulut/tünel) **hem de** tüm ürün katmanı (`product/`: girdi düzeltme, F2 kalite, video kare seçimi, FLAME I/O, UV doku pişirme, iris ölçeği, GLB, FastAPI sunucusu + `assets/tools.json` + `tools/` + `web/` Three.js arayüzü ve 12 burun aracı) `core-b` dalında uçtan uca geliştirilir.
- **Sözleşme Uyumluluğu:** Tüm arayüz, API ve klasör şemaları `plan_b/ortak_sozlesme.md` ile %100 uyumludur; istenirse Plan A ile tek komutla entegre olabilir.

## Kırmızı Çizgiler (Kesin Yasaklar)
1. Kişi 1 üretim süresi `> 10 dk` olursa benzerlik puanı **0** ve takım elenir. Hedef: B-V `< 1 dk` (+20), B-P `< 3 dk` (+10).
2. 2D rötuş veya dokusuz (gri) mesh → A kriteri (40 puan) **0**.
3. Ücretli/kapalı 3D üretim/rekonstrüksiyon API'leri **kesinlikle yasak** (açık modeller ve kodlama asistanları serbest).
4. Kişisel fotoğraflar, videolar, FLAME dosyaları ve model ağırlıkları **asla** git reposuna girmez (`.gitignore` zorunlu).
5. Ticari olmayan (NC) her bileşen `LICENSES.md` ve `README.md`'de **⚠️** ile açıkça işaretlenir.

## Teknik Sözleşme ve Konvansiyonlar
- **Girdi klasörü (`out/<kisi_id>/inputs/`):** EXIF düzeltilmiş PNG'ler (`00_on.png`, `01_sag45.png`, `02_sol45.png`, `[03_sag90.png, 04_sol90.png]`, `[10_f00.png ...]`) + `inputs.json`. Dosya adı sırası = görüş sırası (B-V en fazla ilk 16 görüş).
- **Çıktı klasörü (`out/<kisi_id>/core/`):**
  - `mesh.npz`: `verts: (5023, 3) float32`, `faces: (9976, 3) int32` — **FLAME 2023 Open topolojisi ve kanonik uzayı** (`x` sağ, `y` yukarı, `z` öne), **METRE**.
  - `cameras.json`: her girdi görüntüsü için orijinal `inputs/` **tam çözünürlüğünde** `K` (piksel), `R` (3×3), `t` (3) — **OpenCV dünya→kamera** (`x` sağ, `y` aşağı, `z` ileri), `kind`.
  - `meta.json`: `{"core": "B-P|B-V|H", "version": "...", "timings_s": {...}, "scale_source": "iris|model", "warnings": [...]}`.
- **Sağ/Sol Tanımı:** Fotoğrafı çekilen kişinin başı kendi sağına ~45° dönük = `sag45`; kendi soluna ~45° dönük = `sol45` (geliştirme setinde ilk çekimde teyit edilir).

## Donanım
- **Yerel Laptop:** AMD Ryzen 7 5700U (GPU yok, 13 GB RAM) — kod geliştirme, birim testleri, git, tarayıcı/ekran kaydı.
- **Colab Pro:** A100 (ölçüm, nihai karar, test günü üretimi; 10:30–13:00 için ≥ 30 birim ayrılır) + L4/T4 (kurulum ve hata ayıklama).
- **Google Drive:** Ortam paketi (`hack/env_p3dmm.tgz`), yedek ağırlıklar (`hack/weights/`), özel geliştirme verisi (`hack/data/`).
- **Kaggle:** T4 x2 (toplu geliştirme seti işleme, parametre taraması, Kişi 2/3 yedeği; bf16 yok → fp16/fp32).

## Mühendislik Kuralları
- Önce plan, sonra kod; her modülün çalıştırma komutu ve otomatik doğrulama testi olacak.
- Bilinmeyen API uydurulmaz; üçüncü parti kaynak kodundan doğrulanır.
- Her geçilen kapıda `git tag` atılır (`b-g1`, `b-g2`, `b-v1`, `b-t1`, `v1.0-freeze`) ve `docs/decisions.md` güncellenir.

## Mevcut Durum
- **Tarih/Saat:** 6 Aralık 2026, ~03:20
- **Faz:** V4 Stüdyo Kalitesi (`core-b` dalında tüm kodlar güncel ve testli):
  - **Otomatik testler:** `pytest core_b/tests` **11/11**, `cd web && npm test` **18/18** (gerçek 5023 FLAME üzerinde mm/derece doğruluğu, simetri, 0 NaN, 0 ters üçgen).
  - **B-V (Hızlı Ana Motor — VGGTFace + FLAME Tam Kafa):** Kaggle T4 üzerinde uçtan uca doğrulandı (`TopBA 0.297 px`, `interior_mean_err = 0.004 mm`). `bv_persistent.py` + `run_fast_bv.py` ile modeller GPU'da tek kez yüklenip sıcak olarak birden çok kişi işlenebilir.
  - **B-P (Yavaş Yedek Motor — Pixel3DMM):** `run_bp.py` + `p3dmm_to_contract.py` + `worker.py` otomatik fallback hazır; henüz B-V ile canlı yan yana GLB kıyası yapılmadı (GPU PC'de `kisi_0` üzerinde ilk kıyas yapılacak).
  - **V4 Doku Pişirme (`product/texture_bake.py`):** 2048² UV, 3D 5023-vertex harmonik dolgu (arka kafa/ense dikiş sıçraması `27.5 → 0.89`), siluet derinlik kenarı reddi + UV gutter, mesh üzerinde düşük frekanslı pozlama eşitleme, göz küresi UV adası sızıntı koruması, boyun/çene altı yaka bastırma, 3D kamera merkezinden otomatik ön fotoğraf tespiti.
  - **Girdi Dayanıklılığı (`product/inputs.py`):** 200 MP Samsung Ultra (`Image.MAX_IMAGE_PIXELS = None`), `.HEIC/.heic`, 10+ açılı zaman damgalı fotoğraflar (`extra_files`) ve `.MOV/.mp4` video kare seçimi (`CAP_PROP_ORIENTATION_AUTO=1`).
  - **Web Arayüzü (`web/`):** 360° klinik stüdyo ışığı, 8× anizotropik doku filtresi, 12 burun aracı, yan yana / perde / ısı haritası / PDF + GLB dışa aktarma.
- **Git'te Olmayan (Yerel GPU PC'ye Taşınacak) Dosyalar:**
  - `assets/flame/` (`flame2023_open.npz`, `flame_uv.npz`, `FLAME_masks.pkl`, `mediapipe_landmark_embedding.npz`, `FLAME2020/`, `FLAME2023/`)
  - Kişi fotoğrafları / videoları (`son fotolar.zip` vb.)
  - Model ağırlıkları (`uv.ckpt`, `normals.ckpt`, `vggt_weights.pt` — `setup_cloud.sh --with-bv` Hugging Face'ten otomatik indirir).
- **GPU'lu PC'de Hızlı Kurulum (Linux / WSL2):**
  1. `git clone -b core-b https://github.com/can-ozyasar/Marmara_Hackathon_3dfacemodel.git && cd Marmara_Hackathon_3dfacemodel`
  2. FLAME dosyalarını `assets/flame/` içine kopyala (veya `HACK_DRIVE_ROOT=...` ile göster).
  3. `bash core_b/setup_cloud.sh --with-bv` (veya sistemde conda/CUDA varsa `/opt/p3dmm` içine kurar).
  4. `cd web && npm install && npm run build && mkdir -p dist/assets/template && cp ../assets/tools.json dist/assets/ && cp ../assets/template/*.json dist/assets/template/`
  5. Test: `PYTHONPATH=. pytest -v core_b/tests` ve `cd web && npm test`.
  6. Sıcak B-V üretimi: `/opt/p3dmm/bin/python -m core_b.run_fast_bv --flame-dir assets/flame --inputs-dir <inputs_dir> --out-dir out/fast --tag v4`
  7. Tam web sunucu + GPU işçi: `bash core_b/start_colab_server.sh` (veya iki terminalde `worker.py` + `product/server.py`).
- **Sıradaki Adımlar (GPU PC):**
  1. `son fotolar` (4 kişi × 10 açı + `.mp4`) üzerinde `B-V` ve `B-P` yan yana kalite + sıcak süre (`< 1 dk`) ölçümü → `docs/benchmark.md` güncellemesi.
  2. Canlı web uygulamasında (`product/server.py` + `core_b/worker.py`) uçtan uca foto yükleme → GLB → burun araçları → PDF/GLB indirme tam provası.
  3. `12:30` kod dondurma öncesi `git tag v1.0-freeze` ve son kontrol.
