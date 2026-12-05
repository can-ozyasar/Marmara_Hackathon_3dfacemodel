# Karar Günlüğü — Plan B (`core-b`)

Bu dosya yarışma boyunca alınan tüm mimari, donanım, model ve kapı kararlarını tarih ve gerekçesiyle kayıt altına alır. Jüri "neden bu seçim, başka ne denendi?" sorularına doğrudan kaynak oluşturur.

---

## 2026-12-05 17:20 — Faz 0: Plan B Başlangıç Kararları

### 1. Repo ve Dal Stratejisi
- **Karar:** Güncel depo kökünde `core-b` dalı oluşturuldu; tüm Plan B geliştirme ve testleri bu dalda yürütülecek, her kapıda etiket (`b-g1`, `b-g2`, `b-v1`, `b-t1`, `v1.0-freeze`) atılacak.
- **Gerekçe:** `ortak_sozlesme.md` §5 gereği `main` ortak ürün katmanı ve sözleşme dalı, `core-a` Plan A çekirdeği, `core-b` Plan B çekirdeği olarak izole edilir.
- **Not:** Kök dizindeki eski `plan_b_pixel3dmm.md` yerine güncel `plan_b/plan_b_pixel3dmm.md` referans alınmaktadır.

### 2. Donanım ve Bulut Mimarisi
- **Karar:** Plan B yerel GPU kullanmaz; tüm kurulum, çıkarım ve test günü üretimi bulutta koşar:
  - **Colab Pro (A100 / L4 / T4):** Kurulum ve hata ayıklama L4/T4'te yapılır; süre ölçümü, nihai kıyas ve test günü üretimi A100'de yapılır. Test günü için en az **30 Colab işlem birimi** ayrılır.
  - **Google Drive:** Paketli `/opt/p3dmm` ortamı (`hack/env_p3dmm.tgz`), yedek ağırlıklar (`hack/weights/`) ve özel geliştirme seti (`hack/data/`) burada tutulur; çalışma sırasında diske kopyalanıp `/content` üzerinde işlenir.
  - **Kaggle T4 x2:** Geliştirme seti toplu işleme, parametre taramaları ve test günü yedeği (T4 bf16 desteklemediği için fp16/fp32).
  - **Yerel Laptop (Ryzen 7 5700U):** Kodlama, birim testleri, git, tarayıcı arayüzü (`cloudflared` tüneli üzerinden) ve saatli ekran kaydı.
- **KVKK Beyanı Kuralı:** Geliştirme/test fotoğrafları asla git'e girmez (`.gitignore` ile engelli), yalnızca takımın özel Colab/Kaggle oturumlarında geçici işlenir ve etkinlik sonunda Drive çöp kutusu dahil tamamen silinir. Sunumda açıkça beyan edilir.

### 3. İki Adaylı Çekirdek Stratejisi (B-P ve B-V)
- **Karar:** Ortak `/opt/p3dmm` (Python 3.9 + CUDA 11.8 + `TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6+PTX"`) ortamında önce **B-P (Pixel3DMM çoklu fotoğraf)** güvenli teslim adayı olarak ayağa kaldırılır; hemen ardından zaman kutulu (22:00 kapısı) **B-V (VGGTFace + FLAME 2023 Open tam kafa tamamlama)** yüksek doğruluk + `< 1 dk` hız adayı devreye alınır.
- **Gerekçe:** B-P tam FLAME kafası üretir ve riski düşüktür; ancak 1–4 dk sürdüğünden `< 1 dk` (+20) hız bonusu için B-V kritik yükseltmedir. İki aday da aynı Pixel3DMM UV ağını paylaştığı için kurulum emeği ortaktır.

### 4. Plan A ↔ Plan B Entegrasyon Sözleşmesi
- **Karar:** Plan A ekibi ortak ürün katmanını (`product/`, `web/`, `assets/tools.json`, `eval/`) geliştirir; Plan B ekibi `core_b/` çekirdeğini ve ortak `product/frames.py` modülünü geliştirir.
- **Bağımsız Doğrulama Önlemi:** Plan B, Plan A'nın `product/` kodu hazır olmasını beklemeden `core_b/validate_contract.py` ile kendi çıktılarını (5023 vertex FLAME topolojisi, metrik ölçek, OpenCV tam çözünürlük kamera izdüşümü) otomatik doğrulayacak şekilde geliştirilir.

### 5. Sağ / Sol Açı Konvansiyonu
- **Karar:** `sag45` / `sag90` = fotoğrafı çekilen kişinin başı **kendi sağına** dönük; `sol45` / `sol90` = **kendi soluna** dönük.
- **Doğrulama:** İlk geliştirme seti çekiminde görsel olarak ve MediaPipe yaw işaretiyle teyit edilip Plan A ekibiyle tek sözleşme olarak sabitlenecektir.

### 6. Açık Hazırlık Maddeleri
- [ ] Colab Pro kalan işlem birimi kontrol edilip buraya yazılacak.
- [ ] FLAME dosyaları (`FLAME 2023 Open`, `FLAME 2023`, `FLAME 2020`, `FLAME_masks.pkl`, `FLAME Mediapipe Landmark Embedding`, opsiyonel `FLAME texture space`) `flame.is.tue.mpg.de` üzerinden indirilip Drive `hack/weights/flame/` altına konacak.
- [ ] `facebook/VGGT-1B-Commercial` Hugging Face erişim formu doldurulacak (onay gelene kadar orijinal `VGGT-1B` NC işaretli kullanılacak).
- [ ] Geliştirme seti + takım çekimi (`data/<kisi_id>/` + `olcum.json`) çekilip Drive özel klasörüne yüklenecek.

---

## 2026-12-05 18:10 — Kritik Kapsam Güncellemesi: Plan B Tam Bağımsız Uçtan Uca Ürün

- **Karar:** Plan B ekibi Plan A'dan hiçbir dosya veya arayüz beklemeyecektir. `core-b` dalında hem **3D çekirdek motoru (`core_b/`: B-P + B-V)** hem de **tam ürün katmanı (`product/` + `assets/tools.json` + `tools/` + `web/` Three.js arayüzü)** uçtan uca geliştirilecektir.
- **Uyumluluk Güvencesi:** Tüm dosya yolları, `mesh.npz`/`cameras.json`/`meta.json` sözleşmesi, FastAPI `/api/...` uç noktaları ve `tools.json` şeması `ortak_sozlesme.md` ile %100 birebir uyumlu tutulacaktır.
- **Donanım Doğrulaması:** Yerel laptopta `Node v22.22.1` ve `npm 9.2.0` mevcuttur; `web/dist` yerel derlenip `vitest` mm/derece doğrulama testleri yerelde koşulacak, ardından Colab sunucusuna taşınacaktır.
- **Aday Seçimi Kuralı:** Önce güvenli tam-kafa adayı **B-P (Pixel3DMM)**, ardından aynı ortamda **B-V (VGGTFace + tam kafa tamamlama)** kurulup geliştirme setinde kıyaslanacak; teslimde **yalnız kazanan tek model** kullanılacak, diğeri sıcak yedek kalacaktır.

---

## 2026-12-05 20:30 — FLAME Doğrulama ve 12 Araç / Ürün Katmanı Kapısı

- **FLAME Topoloji Doğrulaması:** `flame2023_Open.pkl` ile `FLAME2023/flame2023_no_jaw.pkl` ve `FLAME2020/generic_model.pkl` üzerinde `faces` birebir eşit (`True`), `v_template` farkı **`0.0000 mm`** olarak doğrulandı. Chumpy kurulmadan özel `Unpickler` ile `assets/flame/flame2023_open.npz` üretildi.
- **Hafif UV Çıkarımı:** 1.26 GB'lık `TextureSpace.zip/FLAME_texture.npz` içinden yasaklı sentetik albedo matrisleri dışarıda bırakılarak yalnızca 161 KB'lık `(vt: 5118×2, ft: 9976×3)` UV koordinatları `assets/flame/flame_uv.npz` dosyasına çıkarıldı (⚠️ NC lisansı `LICENSES.md`'de işaretli).
- **Anatomik Noktalar ve 12 Araç Ağırlıkları:** `tools/build_regions.py` ile 5023-vertex gerçek FLAME 2023 Open şablonunda 24 anatomik nokta, 58 vertex'li `nostril` koruma bölgesi, x-ayna haritası (`mirror.json`), 5118→5023 UV-dikiş haritası (`split_map.json`) ve 3-iterasyon Laplacian yumuşatmalı jeodezik+smoothstep 12 araç ağırlıkları (`regions.json`) üretildi.
- **Test Doğrulaması:** Python uçtan uca testleri (`9/9 pytest`) ve gerçek FLAME 2023 Open üzerinde `vitest` 12 araç mm/derece ±%1, simetri, üçgen bütünlüğü ve `< 5 ms` hız testleri koşuldu.
