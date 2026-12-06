# Burun3D — Fotoğraftan 3D Burun Simülasyonu (`core-b` / Plan B)

> **Takım Kodu:** `43AM9Q` · **Etkinlik:** Marmara Bölgesi Yapay Zekâ Hackathonu (Pro Sicht) · **Dal:** `core-b`

**Burun3D**, sıradan bir akıllı telefonla çekilen **3–6 fotoğraftan** (veya kısa bir baş çevirme videosundan) **1 dakikanın altında** gerçek milimetrik ölçekli, **%100 kişinin kendi fotoğraflarından dokulu**, 360° tam kafalı 3D model üreten ve tarayıcı içinde **60 FPS** hızında etkileşimli rinoplasti simülasyonu sunan uçtan uca bir sistemdir.

### Öne Çıkanlar
- **⚡ `< 1 dk` Üretim Hızı (Ücretsiz Tesla T4):** Kalıcı GPU işçisi (`:8001`) ile sıcak çalışmada 10 açılı fotoğraflarda **`57.4 – 58.0 sn`** toplam süre (`~22 sn` 3D çekirdek + `~34 sn` 2048² doku + `0.7 sn` GLB).
- **🎨 %100 Gerçek Fotoğraftan 2048×2048 Doku:** Difüzyon, GAN veya sentetik şablon ten rengi kullanılmaz. Çoklu görüş projeksiyonu, arka yarımküre koruması, dış siluet erozyonu ve 3D yüzey üzerinde harmonik difüzyon ile dikişsiz doku pişirilir (dikiş atlaması: `27.5 → 0.89`).
- **📐 Gerçek Milimetrik Ölçek (`mm`):** İris / göz bebekleri arası mesafe (IPD) kalibrasyonu ile 3D model gerçek metre/milimetre ölçeğine oturtulur — arayüzdeki `1 mm` değişiklik gerçekten `1 mm`'dir.
- **🧠 360° Tam Kafa Tamamlama + İç Boşluk Koruması:** Ön yüz geometrisi **FLAME 2023 Open** (`5023` vertex, `9976` üçgen) tam kafa topolojisine oturtulur; göz yuvası, burun deliği tüpü ve ağız içi boşluklar için ağırlık koruması (`w=0`) ve 1-halka medyan diken filtresi uygulanır.
- **🩺 Tarayıcı İçi 12 Rinoplasti Aracı + 6 Klinik Ölçüm:** Sunucuya geri dönmeden anında 60 FPS düzenleme, **Yan Yana / Perde / Değişim Isı Haritası**, **Önce–Sonra GLB**, **OBJ+MTL+PNG**, **JSON rapor**, **6-görünüm klinik pafta** ve tek tıkla **KVKK Veri Silme**.
- **🛡️ İki Adaylı Yedekli Çekirdek:** Birincil hızlı motor **Plan B-V (`VGGTFace`)**, başarısızlık durumunda otomatik olarak **Plan B-P (`Pixel3DMM`)** yedeğine düşer.

---

## 1. Sistem Mimarisi

```mermaid
flowchart LR
    A["Telefon Fotoğrafları<br/>(0°, ±45° zorunlu;<br/>±90°, alt açı, video ops.)"] --> B["Girdi & Kalite Kapısı<br/>product/inputs.py<br/>product/quality.py"]
    B --> C["Sıcak GPU İşçisi (:8001)<br/>core_b/worker.py<br/>Plan B-V (VGGTFace + VGGT-1B + UV)<br/>Yedek: Plan B-P (Pixel3DMM)"]
    C --> D["Tam Kafa Tamamlama<br/>core_b/complete_head.py<br/>FLAME 2023 Open (5023v)"]
    D --> E["Metrik Ölçek + 2048² Doku<br/>product/scale.py<br/>product/texture_bake.py"]
    E --> F["Dışa Aktarım<br/>GLB / OBJ / mesh.json / PNG<br/>product/server.py (:8000)"]
    F --> G["Burun3D Web Arayüzü<br/>React 19 + Three.js<br/>12 Araç · 6 Ölçüm · 60 FPS"]
```

### Aşama Aşama İş Akışı
1. **Girdi Normalizasyonu (`product/inputs.py`, `product/quality.py`):**
   - EXIF yönü (`exif_transpose`) uygulanır; **iPhone HEIC/HEIF** ve **200 MP Samsung Ultra** fotoğrafları sorunsuz işlenir; EXIF 35 mm eşdeğer odak uzaklığı okunur.
   - Her fotoğraf için ışık (karanlık/parlama), netlik (Laplacian varyansı), yüz alanı ve baş açısı (MediaPipe varsa) kontrol edilir; yükleme sırasında anlık Türkçe uyarılar (`POST /api/check`) döner.
2. **Sıcak 3D Yeniden Yapılandırma Çekirdeği (`core_b/bv_persistent.py`, `core_b/worker.py`):**
   - `facer` (RetinaFace + FaRL yüz bölütleme), **Pixel3DMM UV ağı**, **VGGT-1B** çoklu görüş derinlik/kamera kestirimi ve **VGGTFace TopBA** (`pycolmap` demet ayarlaması + `largesteps` şablon optimizasyonu) GPU belleğinde sıcak tutulur (`~28 sn` tek seferlik soğuk açılış).
   - BA aşamasında düşen görüşler varsa `align_and_match_ba_cameras` (`SO(3)` + ölçek hizalaması) ile kamera kayması engellenir.
3. **360° Tam Kafa Tamamlama (`core_b/complete_head.py`):**
   - Yalnızca ön yüzü kapsayan nokta/mesh çıktısı, barisentrik UV eşlemesi ve yumuşak geçiş ağırlıklarıyla **FLAME 2023 Open** (`5023` vertex, `9976` üçgen) şablonuna oturtulur.
   - **İç Boşluk Koruması:** Göz yuvası kesesi (`192` vertex), burun deliği tüpü tavanı (`66` vertex) ve ağız içi derin boşluk (`147` vertex) için `w=0` maskesi uygulanarak göz/burun deliğinde yüzeylerin iç içe geçmesi önlenir.
   - **2-Geçişli 1-Halka Medyan Filtre:** `> 3 mm` izole iğne/diken bozulmaları gerçek burun kemerine dokunmadan bastırılır.
4. **İris Metrik Kalibrasyonu ve V4.2 Stüdyo Doku Pişirme (`product/scale.py`, `product/texture_bake.py`):**
   - İris/IPD referansıyla model gerçek metrik ölçeğe (metre) kalibre edilir.
   - `2048×2048` UV atlası önbelleklenir (`uv_atlas_cache_2048.npz`); görünürlük ve görüş açısı ağırlıklarıyla tüm fotoğraflardan yüksek çözünürlüklü gerçek ten rengi toplanır.
   - **Arka Yarımküre Kamera Koruması** (`cam_z_cos < -0.05`) çift kulak artefaktını engeller; **dış siluet erozyonu** çene/burun kenarlarına beyaz duvar rengi taşmasını önler; hiçbir kameranın göremediği küçük bölgeler **5023-vertex 3D mesh üzerinde harmonik difüzyon** + UV ada kenarı doldurma (gutter fill) ile dikişsiz tamamlanır.
5. **Tarayıcı İçi 3D Burun Düzenleyici (`web/`):**
   - FLAME'in sabit topolojisi sayesinde **18 anatomik çapa**, **363 burun bölgesi vertex'i** ve ayna simetri tablosu (`assets/template/arayuz_template.json`) her kişide birebir geçerlidir.
   - `web/src/lib/nose/deform.ts` yumuşak sönümlemeli (smooth falloff) ve dudak korumalı (`lipGuard`) deformasyon uygular; `web/src/lib/nose/refine.ts` orijinal FLAME vertex konumlarını bozmadan **1'e 4 kenar-orta nokta yüzey alt-bölümlemesi** ile pürüzsüz görüntü sunar.

---

## 2. Kullanılan Teknolojiler ve Modeller

### Yapay Zekâ, 3D Geometri ve Arka Uç
| Katman | Teknoloji / Model | Görev |
|---|---|---|
| **Çoklu Görüş 3D + Kamera** | `VGGT-1B` + `VGGTFace` (`TopBA`, `pycolmap 3.10`, `largesteps`) | Fotoğraflardan 3D yüz geometrisi ve kamera parametreleri |
| **UV & Yedek 3D Motor** | `Pixel3DMM` (UV ağı + opsiyonel tam takip yedeği B-P) | Yoğun yüz UV tahmini ve güvenli yedek çekirdek |
| **Tam Kafa Şablonu** | `FLAME 2023 Open` (`5023` vertex, `9976` üçgen, chumpy'siz `flame_io.py`) | Sabit anatomik topoloji, tam kafa tamamlama, simetri ve ölçümler |
| **Yüz Tespiti & Maskeleme** | `facer` (RetinaFace + FaRL), `MediaPipe Face Landmarker` | Sıkı baş kırpımı, yüz bölütleme, açı kestirimi ve iris kalibrasyonu |
| **Doku & 3D Dışa Aktarım** | `NumPy`, `SciPy`, `Pillow` + `pillow-heif`, `OpenCV`, `trimesh` | 2048² çoklu görüş doku pişirme, harmonik difüzyon, GLB / OBJ üretimi |
| **Sunucu & Bulut Erişimi** | `FastAPI`, `Uvicorn`, `cloudflared` (`--protocol http2`) | REST API, sıcak GPU işçi mimarisi (`:8001` ↔ `:8000`), tünel |

### Ön Yüz (`web/` — `Burun3D`)
| Katman | Teknoloji | Görev |
|---|---|---|
| **Çatı & Dil** | `React 19`, `TypeScript`, `Vite 8` | Modern tek sayfa uygulama (SPA), ön-derlenmiş `web/dist/` |
| **Tasarım Sistemi** | `Tailwind CSS v4`, `shadcn/ui`, `Base UI`, `Lucide`, `Geist` | Klinik, sade ve responsive arayüz |
| **3D Görüntüleme** | `Three.js` (`0.187`), 360° stüdyo ışıklandırma | Etkileşimli 3D sahne, 6 hazır kamera açısı, yakınlaştırma, ısı haritası |
| **Deformasyon & Test** | `deform.ts`, `refine.ts`, `Vitest 5` | 12 araç, 6 ölçüm, geri/ileri al, 51 otomatik doğrulama testi |

---

## 3. 3D Burun Düzenleme ve Klinik Özellikler

### 12 Rinoplasti Aracı (`web/src/lib/nose/tools.ts`)
| Kategori | Araç | Aralık | Birim | Varsayılan Açı |
|---|---|---:|:---:|---|
| **Temel** | Burun sırtı kemeri (`dorsum_hump`) | `-4.0` … `+2.0` | `mm` | Sağ 90° |
| **Temel** | Burun ucu çıkıklığı (`tip_projection`) | `-4.0` … `+4.0` | `mm` | Sağ 90° |
| **Temel** | Burun ucu rotasyonu (`tip_rotation`) | `-15.0` … `+15.0` | `°` | Sağ 90° |
| **Temel** | Burun ucu genişliği (`tip_width`) | `-3.0` … `+1.0` | `mm` | Ön |
| **Temel** | Kanat tabanı genişliği (`alar_base_width`) | `-4.0` … `+2.0` | `mm` | Alttan |
| **Temel** | Burun sırtı genişliği (`dorsum_width`) | `-2.0` … `+2.0` | `mm` | Ön |
| **İleri** | Burun kökü (`radix`) | `-3.0` … `+3.0` | `mm` | Sağ 90° |
| **İleri** | Burun uzunluğu (`nose_length`) | `-3.0` … `+3.0` | `mm` | Sağ 90° |
| **İleri** | Kolumella görünürlüğü (`columella_show`) | `-2.5` … `+2.5` | `mm` | Sağ 90° |
| **İleri** | Kanat şişkinliği (`alar_flare`) | `-3.0` … `+2.0` | `mm` | Alttan |
| **İleri** | Eğrilik / deviasyon düzeltme (`deviation`) | `0` … `100` | `%` | Ön |
| **İleri** | Supratip kırılımı (`supratip`) | `-2.5` … `+2.0` | `mm` | Sağ 90° |

### 6 Canlı Klinik Ölçüm & Kıyaslama
- **Ölçümler (`deform.ts`):** Burun uzunluğu (`mm`), Uç çıkıklığı (`mm`), Nazolabial açı (`°`), Nazofrontal açı (`°`), Kanat tabanı genişliği (`mm`), Uç genişliği (`mm`) — 3D sahnede ölçüm çizgileriyle birlikte gösterilir.
- **Kıyaslama Modları:** Tek görünüm · Yan Yana (senkron kamera) · Perde (sürgülü önce/sonra) · Değişim Isı Haritası (`mm`).
- **Dışa Aktarım:** Orijinal GLB (`before`), Düzenlenmiş GLB (`after`), OBJ + MTL + 2048² PNG arşivi, JSON parametre/ölçüm raporu ve 6-görünüm klinik pafta (`PNG`).

---

## 4. Veri, Şablon ve Model Ağırlıkları

KVKK ve MPI-IS FLAME yeniden dağıtım lisans kuralları gereği **kişi fotoğrafları, videolar, FLAME `.pkl`/`.npz` dosyaları ve büyük model ağırlıkları Git reposuna dahil edilmez** (`.gitignore`).

### Gerekli FLAME Dosyaları (`assets/flame/`)
Resmî [FLAME (MPI-IS)](https://flame.is.tue.mpg.de/) portalından indirilen dosyalar `assets/flame/` klasörüne yerleştirilir (ayrıntılar: [`assets/flame/README.md`](assets/flame/README.md)):

```text
assets/flame/
├── flame2023_open.npz                  # FLAME 2023 Open (CC-BY-4.0, chumpy'siz)
├── flame_uv.npz                        # Yalnızca UV topolojisi (vt: 5118x2, ft: 9976x3 — sentetik albedo YOK)
├── FLAME_masks.pkl                     # Anatomik bölge maskeleri (face, nose, eye_region vb.)
├── mediapipe_landmark_embedding.npz    # MediaPipe 105-landmark barisentrik eşleme
├── FLAME2020/generic_model.pkl         # Pixel3DMM / MICA uyumu için (⚠️ NC)
└── FLAME2023/flame2023_no_jaw.pkl      # Pixel3DMM uyumu için (⚠️ NC)
```

### Otomatik İndirilen Model Ağırlıkları (`core_b/setup_cloud.sh`)
- `facebook/VGGT-1B` (`model.pt` → `third_party/vggtface/pretrained_weights/vggt_weights.pt`, ~5 GB)
- `alexnasa/pixel3dmm` (`uv.ckpt`, `normals.ckpt` → `third_party/pixel3dmm/pretrained_weights/`)
- `facer` ağırlıkları (`retinaface/mobilenet`, `farl/celebm/448` — ilk çalıştırmada otomatik önbelleklenir)

### Önerilen Fotoğraf Çekim Protokolü (`data/photos/`)
- **Zorunlu 3 Açı:** Ön (`0°`), Sağ 45° (`+45°`), Sol 45° (`-45°`)
- **Önerilen 3 Opsiyonel Açı:** Sağ Profil (`+90°`), Sol Profil (`-90°`), Alt Açı / Burun Delikleri (`bottom`) — veya 5–10 sn yatay kafa çevirme videosu (`.mp4`/`.mov`)
- **Çekim İpuçları:** Doğal ve eşit ışık, nötr ifade, gözlüksüz, saçların kulak/alnı kapatmadığı kadraj. Desteklenen biçimler: `.jpg`, `.png`, `.heic`, `.heif` (200 MP dahil). Ayrıntılar: [`data/photos/README.md`](data/photos/README.md).

---

## 5. Kurulum ve Çalıştırma

### A. Bulut GPU Kurulumu (Kaggle T4 veya Google Colab T4 / L4 / A100)
Ön-derlenmiş `web/dist/` dosyaları repoda hazır geldiği için bulutta `npm install` gerekmez.

```bash
# 1. Repoyu klonla
git clone -b core-b --single-branch https://github.com/can-ozyasar/Marmara_Hackathon_3dfacemodel.git repo
cd repo

# 2. FLAME dosyalarını assets/flame/ içine yerleştir (veya HACK_DRIVE_ROOT ile bağla)

# 3. Ortamı (/opt/p3dmm: Python 3.9 + CUDA 11.8 + PyTorch3D + nvdiffrast + Pixel3DMM + VGGTFace) kur
bash core_b/setup_cloud.sh --with-bv

# 4. Sıcak GPU işçisi (:8001) + FastAPI sunucusu (:8000) + Cloudflare tünelini başlat
bash core_b/start_colab_server.sh b-v
```

> **İpucu (Colab / Kaggle):** `bash core_b/setup_cloud.sh --pack` ile kurulu `/opt/p3dmm` ortamını Drive'a (`env_p3dmm.tgz`) paketleyip sonraki oturumlarda `--restore` ile `< 90 sn` içinde geri açabilirsiniz.

### B. CLI ile Tek Kişi Uçtan Uca İşleme
```bash
PYTHONPATH=. /opt/p3dmm/bin/python core_b/run_fast_bv.py \
  --inputs-dir out/kisi_0/inputs \
  --out-dir out/kisi_0 \
  --flame-dir assets/flame \
  --tex-size 2048
```

### C. Yerel Arayüz Geliştirme (`web/`)
```bash
cd web
npm install
npm run dev       # Yerel geliştirme (Vite)
npm run build     # Üretim derlemesi -> web/dist/
```

### D. REST API Uç Noktaları (`product/server.py`)
| Metot & Yol | Açıklama |
|---|---|
| `GET /api/health` | Sunucu, FLAME ve sıcak GPU işçisi (`ready`) durumu |
| `GET /api/template` | FLAME 18 çapa, 363 burun vertex'i ve ayna tablosu (`arayuz_template.json`) |
| `POST /api/check` | Tek fotoğraf için anlık kalite/ışık/netlik/yüz kontrolü |
| `POST /api/reconstruct` | `front`, `right45`, `left45` (+ opsiyonel `right90`, `left90`, `bottom`, `video`) ile 3D üretim başlatır |
| `GET /api/jobs/{id}` | İş durumu, aşama (`stage_tr`), ilerleme, gerçek `elapsed_s` ve uyarılar |
| `GET /api/jobs/{id}/mesh.json` | UV-split FLAME mesh JSON (tarayıcı editörü için) |
| `GET /api/jobs/{id}/texture.png` | 2048×2048 gerçek fotoğraf ten dokusu |
| `GET /api/jobs/{id}/model.glb` | Dokulu GLB (FLAME kanonik uzayı, metre) |
| `GET /api/jobs/{id}/model_obj.zip` | `model.obj` + `model.mtl` + `texture.png` arşivi |
| `DELETE /api/jobs/{id}` | **KVKK:** Kişinin tüm yüklenen fotoğraflarını ve üretilen 3D dosyalarını kalıcı olarak siler |

---

## 6. Performans ve Kalite Kıyaslaması (Gerçek Ölçümler)

Tüm süreler ücretsiz **Kaggle NVIDIA Tesla T4 (15 GB VRAM)** üzerinde, `time.perf_counter()` ile gerçek ölçüm alınarak kaydedilmiştir (ayrıntılar: [`docs/benchmark.md`](docs/benchmark.md)):

| Yapılandırma | GPU | Görüş Sayısı | Soğuk Yükleme | 3D Çekirdek | 2048² Doku + GLB | **Toplam Süre** | VRAM | Not |
|---|---|---:|---:|---:|---:|---:|---:|---|
| B-V (V1 soğuk) | Tesla T4 | 12 (5 foto + 7 video) | ~65 s | 97.5 s | 25.4 s (1024²) | **129.1 s** | <14.5 GB | `0.2968 px` BA hatası |
| B-V (V4.1 sıcak) | Tesla T4 | 10 (`kisi1`) | 28.1 s *(1 kez)* | 23.69 s | 33.59 s + 0.75 s | **58.04 s** | <14.5 GB | 4.8 MB GLB, dikiş `0.89` |
| B-V (V4.1 sıcak) | Tesla T4 | 10 (`kisi2`) | 28.1 s *(1 kez)* | 22.11 s | 35.00 s + 0.72 s | **57.83 s** | <14.5 GB | 5.1 MB GLB |
| B-V (V4.1 sıcak) | Tesla T4 | 10 (`kisi3`) | 28.1 s *(1 kez)* | 21.84 s | 34.86 s + 0.74 s | **57.44 s** | <14.5 GB | 5.1 MB GLB |

> **Şeffaf Süre Ölçümü:** Sunucu kronometresi fotoğrafların yüklenmesi bittiği an (`upload_done`) başlar ve model diske yazılıp `done` olduğunda durur. Tarayıcıdaki canlı sayaç buna ek olarak internet/tünel üzerinden fotoğraf yükleme ve mesh indirme süresini (~2–3 sn) de gösterir.

---

## 7. Otomatik Testler

Projenin hem Python 3D/ürün boru hattı hem de TypeScript burun deformasyon motoru otomatik testlerle doğrulanmıştır:

```bash
# Python çekirdek + sözleşme + V4 doku testleri (11/11)
PYTHONPATH=. python3 -m pytest -q core_b/tests

# TypeScript 12 araç (mm/derece doğruluğu, simetri, lipGuard) + 1'e 4 alt-bölümleme testleri (51/51)
cd web && npx vitest run --testTimeout=15000
```

---

## 8. Depo Yapısı

```text
.
├── core_b/                     # Plan B 3D çekirdek motoru (B-V birincil, B-P yedek)
│   ├── bv_persistent.py        # Kalıcı GPU bellek-içi VGGTFace + UV + FLAME motoru
│   ├── complete_head.py        # FLAME 2023 Open tam kafa tamamlama + iç boşluk & diken koruması
│   ├── camera_utils.py         # EXIF intrinsics, baş kırpımı, BA kamera hizalama
│   ├── run_bv.py / run_bp.py   # B-V (VGGTFace) ve B-P (Pixel3DMM) çalıştırıcıları
│   ├── worker.py               # Kalıcı HTTP GPU işçisi (:8001)
│   ├── contract.py             # Standart core/ çıktı sözleşmesi ve doğrulama
│   ├── setup_cloud.sh          # Colab / Kaggle tek komut kurulum ve pack/restore betiği
│   ├── start_colab_server.sh   # :8001 + :8000 + cloudflared başlatıcısı
│   └── tests/                  # 11 pytest birim ve uçtan uca test
├── product/                    # Ortak ürün katmanı
│   ├── server.py               # FastAPI sunucusu (:8000) + REST API + web/dist servisi
│   ├── texture_bake.py         # V4.2 2048² çoklu görüş doku pişirme + 3D harmonik difüzyon
│   ├── flame_io.py             # Chumpy'siz FLAME 2023 Open yükleyici & UV seam split
│   ├── inputs.py / quality.py  # EXIF/HEIC/200MP hazırlık ve F2 fotoğraf kalite kapısı
│   ├── scale.py                # İris/IPD tabanlı metrik ölçek kalibrasyonu
│   ├── frames.py               # Videodan keskin & çok açılı kare seçici
│   └── export_glb.py           # Standart dokulu GLB dışa aktarıcı
├── web/                        # Burun3D React 19 + Tailwind v4 + Three.js arayüzü
│   ├── src/lib/nose/           # 12 rinoplasti aracı, 6 klinik ölçüm, 1'e 4 alt-bölümleme + 51 vitest
│   ├── src/components/         # UploadScreen, ProcessingScreen, Editor, Viewer, ToolPanel
│   └── dist/                   # Ön-derlenmiş üretim paketi
├── assets/
│   ├── template/               # FLAME çapaları, 363 burun bölgesi, ayna ve split haritaları
│   ├── tools.json              # 12 araç şeması
│   └── flame/                  # (Gitignored) Yerel/bulut FLAME şablon yerleşimi
├── tools/                      # FLAME anatomik bölge oluşturucu (build_regions.py)
├── docs/                       # Kıyaslama (benchmark.md) ve mimari karar günlüğü (decisions.md)
├── LICENSES.md                 # Detaylı üçüncü parti lisans ve ⚠️ NC beyanı
└── LICENSE                     # Proje kaynak kodu lisansı
```

---

## 9. Lisans Beyanı (`⚠️` NC Şeffaflığı), KVKK ve Tıbbi Uyarı

### Üçüncü Parti Modeller ve Lisanslar
Ticari kullanıma izin vermeyen (Non-Commercial) tüm bileşenler aşağıda ve [`LICENSES.md`](LICENSES.md) içinde **`⚠️`** ile açıkça işaretlenmiştir:

| Bileşen | Görev | Lisans | Ticari Kullanım |
|---|---|---|---|
| **FLAME 2023 Open** | 5023-vertex tam kafa şablonu | CC-BY-4.0 | Evet (atıf ile) |
| **Pixel3DMM** | UV tahmini ve B-P yedek motor | CC-BY-NC 4.0 | ⚠️ **Hayır (NC)** |
| **VGGT-1B ağırlıkları** | Çoklu görüş kamera & 3D nokta haritası | CC-BY-NC 4.0 | ⚠️ **Hayır (NC)** |
| **VGGTFace kodu** | TopBA demet ayarlaması | MIT (zincir NC) | ⚠️ **Zincir NC** |
| **nvdiffrast** | Diferansiyel rasterleştirme | NVIDIA Source License | ⚠️ **Hayır (NC)** |
| **FLAME 2020 / 2023 (no_jaw) & UV** | B-P uyumu ve UV topolojisi | FLAME Araştırma | ⚠️ **Hayır (NC)** |
| **PyTorch3D, MediaPipe, Three.js, React, FastAPI, pycolmap, trimesh, cloudflared** | Altyapı, arayüz ve sunucu | MIT / Apache-2.0 / BSD | Evet |

> **Ticarileştirme Yolu:** Ürün katmanı (`product/`), 3D burun düzenleyici (`web/`), 12 araç + 6 ölçüm ve tam kafa şablonu (`FLAME 2023 Open`) ticari kullanıma uygundur. Modüler `core/` sözleşmesi sayesinde ticarileştirme aşamasında yalnızca 3D çekirdek katmanı `VGGT-1B-Commercial` ve ticari lisanslı bir UV/yüz ağı ile değiştirilebilir; ürünün geri kalanı değişmeden çalışır.

### KVKK ve Gizlilik
- Kişisel fotoğraf ve videolar asla Git deposuna eklenmez (`.gitignore`).
- Yüklenen dosyalar sunucuda yalnızca geçici oturum dizininde (`out/job_<id>`) işlenir.
- Arayüzdeki **"Verileri Sil"** düğmesi (`DELETE /api/jobs/{id}`) tüm ham fotoğrafları, ara dosyaları ve üretilen 3D modelleri diskten ve bellekten anında kalıcı olarak siler.

### Tıbbi Uyarı
Bu uygulama yalnızca hekim–danışan iletişimini destekleyen görsel bir **ön simülasyon ve ölçüm** aracıdır; tıbbi bir cihaz değildir ve cerrahi sonuç garantisi vermez.

---

### İlgili Dokümanlar
- [Performans ve VRAM Kıyaslama Tablosu (`docs/benchmark.md`)](docs/benchmark.md)
- [Mimari Karar Günlüğü (`docs/decisions.md`)](docs/decisions.md)
- [Ayrıntılı Lisans Beyanı (`LICENSES.md`)](LICENSES.md)
- [FLAME Kurulum Rehberi (`assets/flame/README.md`)](assets/flame/README.md)
- [Fotoğraf Yerleşim Rehberi (`data/photos/README.md`)](data/photos/README.md)
