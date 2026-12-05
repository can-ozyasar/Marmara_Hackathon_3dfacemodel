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
- **Tarih/Saat:** 5 Aralık 2026, ~20:35
- **Faz:** Faz 1–4 kodlaması tamamlandı (tam bağımsız uçtan uca Plan B):
  - `assets/flame/`: 6 FLAME zip doğrulandı (`flame2023_open.npz`, `flame_uv.npz` 161 KB, `FLAME_masks.pkl`, `mediapipe_landmark_embedding.npz`, `FLAME2023_no_jaw` topoloji farkı `0.0000 mm`).
  - `core_b/`: `contract.py`, `camera_utils.py`, `recover_cameras.py`, `validate_contract.py`, `complete_head.py`, `p3dmm_to_contract.py`, `run_bp.py`, `run_bv.py`, `worker.py`, `setup_cloud.sh`, `start_colab_server.sh`, `smoke_test.py`.
  - `product/`: `inputs.py`, `quality.py`, `frames.py`, `flame_io.py`, `raster.py`, `texture_bake.py`, `scale.py`, `export_glb.py`, `server.py`.
  - `assets/tools.json`, `tools/build_regions.py`, `tools/vertex_picker.html`, `assets/template/{anchors,regions,mirror,split_map}.json`, `scripts/run_test_person.sh`.
  - `web/`: Tam yerel paketli Three.js + jsPDF klinik arayüzü (F1–F19).
- **Sıradaki Adım:** Faz 5 — Geliştirme fotoğraflarının çekimi + Colab A100/L4 üzerinde `setup_cloud.sh` ile B-P / B-V çalıştırma, hız optimizasyonu (`< 1 dk`) ve tam prova.
