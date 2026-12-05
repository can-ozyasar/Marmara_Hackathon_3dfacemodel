# PLAN B — Pixel3DMM (Yüksek doğruluk çekirdeği)

> **Ekip:** B1 (RTX 5050 laptop, Ubuntu / WSL2) + B2 (Colab A100 + Kaggle T4)
> **Kod dondurma:** 6 Aralık 12:30 · Hazırlanma: 5 Aralık 2026, 15:24
> Paralel yürüyen diğer plan: `plan_a_flame_fit.md`. Ayrıntılı gerekçeler: `arastirma_raporu.md`.

---

## 1. Amaç ve yaklaşım

İki ekip iki farklı 3D yüz çekirdeği geliştiriyor. 07:00'deki ölçümle daha doğru (benzerlik + hız) olan Kişi 1 için seçilecek. Diğeri Kişi 2/3 üretimine ve yedek olarak ayrılacak, yani emek boşa gitmeyecek.

**Plan B'nin fikri:** [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm), fotoğraftaki her piksel için yüz yüzeyinin **UV koordinatını ve normalini** tahmin eden ağlarla FLAME kafa şablonunu oturtur. Burun dahil yüz yüzeyi piksel düzeyinde ipuçlarıyla oturtulduğu için **geometrik doğrulukta güçlüdür**.

**Neden güveniyoruz:**
- Mayıs 2025'ten beri açık kod (~1,5 yıl), ~547 yıldız, 52 fork.
- **Resmî çoklu fotoğraf modu ve örneği** var (`media/example_multi_images`).
- FLAME 2023 desteği var.
- Bilinen sorunlar issue'larda belgelenmiş (§3.4).
- 2026'da çıkan yeni makaleler (Skullptor, UIKA, MeshLAM, Face Anything) "denenmemiş" oldukları için bilerek seçilmedi.

**Zayıf yanları:**
- Yalnız Linux'ta çalışır.
- Kurulumu zor: pytorch3d ve nvdiffrast derlenmeli.
- README süre bilgisi vermiyor; hız belirsiz, kişi başı birkaç dakika beklenebilir.
- Lisansların çoğu ticari kullanıma kapalı.

**Hedef süre:** < 3 dk (**+10**), mümkünse < 1 dk (+20).

### Bileşenler ve lisanslar (hepsi README'de ⚠️ ile işaretlenecek)

| Bileşen | Görev | Lisans |
|---|---|---|
| Pixel3DMM | Piksel başına UV + normal tahmini, FLAME takibi/oturtma | **CC‑BY‑NC 4.0** |
| FLAME 2023 (no_jaw) | şablon | FLAME araştırma lisansı (**NC**) |
| MICA | kimlik şekli önseli (FLAME 2023 ile kapatılır: `ignore_mica=True`) | **NC** |
| facer (FaRL) | yüz bölütleme | lisansı kontrol edilecek |
| PIPNet | landmark | MIT |
| pytorch3d / nvdiffrast | render | BSD / **NVIDIA NC** |

> Hackathon kuralları ticari olmayan lisansa izin veriyor; yeter ki README'de işaretlensin. Ama ürün hakkı Pro Sicht'e geçeceği için, kalite eşitse Plan A lehine bir eşitlik bozucu sayılır.

---

## 2. Makine dağılımı ve **en önemli şart**

| Kişi | Makine | Ana iş |
|---|---|---|
| **B1** | **RTX 5050 laptop** (Ubuntu 22.04 / WSL2, CUDA 12.8) | Pixel3DMM'i 5050'ye uyarlamak. **Plan B'nin geliştirme seti değerlendirmesi ve test günü üretimi yalnız bu makinede yapılır** |
| **B2** | Colab A100 + Kaggle T4 | Kurulum provası ve geliştirme (takımın kendi fotoğraflarıyla), parametre taramaları, hız denemeleri, sözleşme çıktısı, karşılaştırma ölçümleri |

**Şart: Pixel3DMM 5050'de yerel olarak çalışmalı.**
- **KVKK:** Colab ve Kaggle'da **yalnız takım üyelerinin kendi (rızalı) fotoğrafları** veya kamuya açık veri kullanılabilir. Geliştirme setindeki gönüllüler ve gizli test seti **internete yüklenemez**.
- Bu yüzden Plan B'nin geliştirme setinde ölçülmesi (07:00 kararı) ve test günü model üretmesi **sadece 5050'de** olabilir. Yalnız Colab'da çalışan bir Plan B'nin karar anında elinde ölçüm, test anında da çıktı olmaz.
- **5050 Blackwell (sm_120):** README CUDA 11.8 ve eski GPU mimarileri için yazılmış; 5050 bunları desteklemiyor. Uyarlama yolu §3.2'de.
- **Güvenlik ağı:** 5050 uyarlaması 20:30'a kadar çalışmazsa B1, 3070 #2'ye (A2'nin makinesi) WSL Ubuntu kurar ve README'deki CUDA 11.8 yolunu izler (§6).

**Uyku vardiyası:** B1 01:00–03:00, B2 03:00–05:00. Aynı anda uyunmaz.

---

## 3. Kurulum (en riskli kısım, 15:30–20:30)

Pixel3DMM'in kurulum betikleri Linux için yazılmış (`.sh`, `make.sh`); Windows'ta doğrudan çalışmaz. İki kurulum **paralel** yürür.

### 3.1 B2: Colab A100 (README'deki yol, en kolay)
- Colab zaten Linux. A100 (sm_80), README'deki CUDA 11.8 ayarlarıyla (`TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6+PTX"`) uyumlu.
- Amaç: yöntemi hızla çalıştırıp doğru komutları, parametreleri ve sorun çözümlerini öğrenmek ve 5050 kurulumuna aktarmak.
- **Yalnız takım üyelerinin fotoğrafları** kullanılır.
- Kaggle T4 (sm_75, README listesinde var) ikinci deney ortamıdır: uzun parametre taramaları orada döner, A100 serbest kalır. T4 bf16 desteklemez, fp16 kullanılır.

### 3.2 B1: 5050 laptop (asıl hedef, Blackwell uyarlaması)
README'den farklı sürümler gerekir:
1. Windows'ta (yönetici): `wsl --install -d Ubuntu-22.04` (yeniden başlatma gerekebilir). NVIDIA'nın Windows sürücüsü WSL içinde CUDA'yı zaten sağlar; WSL içine ayrı sürücü **kurulmaz**. Windows sürücüsü Blackwell'i ve CUDA 12.8'i destekleyecek kadar yeni olmalı (`nvidia-smi` ile kontrol).
2. WSL içinde Miniconda → **Python 3.10** (README 3.9 diyor ama yeni PyTorch'larla 3.10 daha güvenli) → **PyTorch ≥ 2.7, cu128 wheel** → conda'dan `cuda-nvcc` **12.8** ve README'deki diğer CUDA kütüphanelerinin (cudart, cublas, cusparse, cusolver, curand, cccl) 12.8 sürümleri → `TORCH_CUDA_ARCH_LIST="12.0"`.
3. `pip install git+https://github.com/facebookresearch/pytorch3d.git@stable` ve `pip install git+https://github.com/NVlabs/nvdiffrast.git`. Bunlar sm_120 için kaynak koddan derlenir. **Derleme 20–40 dk sürebilir**; bu sırada 4. ve 5. adımlara geçilir. pytorch3d derlemesi hata verirse `main` dalı denenir.
4. **Yeni PyTorch yaması:** PyTorch 2.6'dan beri `torch.load` varsayılan olarak `weights_only=True`. Repodaki issue #12 tam olarak bu. Ağırlık yükleyen satırlara `weights_only=False` eklenir.
5. `requirements.txt` içindeki sabitlenmiş eski sürümler yeni PyTorch'la çakışırsa sabitleme kaldırılır; çakışan paket tek tek çözülür.

### 3.3 Her iki ortamda ortak adımlar
- `pip install -e .` (README'de "pip instal" yazım hatası var).
- `install_preprocessing_pipeline.sh` için **bilinen tuzaklar:**
  - `git clone git@github.com:...` satırları (facer, MICA) SSH anahtarı ister. Önceden `https://github.com/...` ile değiştirin.
  - Ağırlıklar `gdown` ile Google Drive'dan iniyor ve **kota hatası** verebilir (repoda "Weights download" konulu kapanmış bir issue var). Dosyalar tarayıcıdan indirilip USB veya takım diskinde **yedeklenmeli**: `pretrained_weights/uv.ckpt`, `pretrained_weights/normals.ckpt`, PIPNet `snapshots/WFLW/pip_32_16_60_r18_l2_l1_10_1_nb10/epoch59.pth`.
  - PIPNet'in `FaceBoxesV2/utils/make.sh` derlemesi (Cython) gerekir; `build-essential` kurulu olmalı.
- **FLAME:** FLAME 2023 (ve MICA için FLAME 2020) FLAME hesabıyla indirilir; A1'in hesabından alınan dosyalar `src/pixel3dmm/preprocessing/MICA/data/` altına konur.
- `~/.config/pixel3dmm/.env` yolları ayarlanır: `PIXEL3DMM_CODE_BASE`, `PIXEL3DMM_PREPROCESSED_DATA`, `PIXEL3DMM_TRACKING_OUTPUT`.

### 3.4 Bilinen açık issue'lar
- **#6:** eksik `uv_valid_verty_noEyes_debug.npy` dosyası
- **#13:** ön işlemede `p3dmm/normals/00000.png` bulunamadı hatası
- **#17:** "kafa tepesi aşırı yüksek, boyun pozu hatalı" → `include_neck=False` kullanılır; kafa tepesi görsel olarak kontrol edilir

### 3.5 Git/Kalma noktaları
- **18:30 (Colab):** `media/example_multi_images` örneği README'deki komutla uçtan uca çalışmalı.
- **20:30 (5050):** aynı örnek 5050'de de çalışmalı. Bu, Plan B'nin karar ve test için **yerel** olarak var olup olmadığını belirler.

---

## 4. Çalıştırma: çoklu fotoğraf modu (README'deki resmî komut)

```bash
python scripts/run_preprocessing.py --video_or_images_path <foto_klasoru>
python scripts/network_inference.py model.prediction_type=normals video_name=<ad>
python scripts/network_inference.py model.prediction_type=uv_map  video_name=<ad>
python scripts/track.py video_name=<ad> iters=100 global_iters=1500 include_neck=False \
  w_exp=0.1 use_mouth_lmk=False w_shape=0.01 w_shape_general=0.001 \
  normal_super=2000.0 sil_super=1000.0 use_flame2023=True ignore_mica=True is_discontinuous=True
```

- README'deki örnek komutta `iters` iki kez yazılmış; ikincisinin `global_iters` olması gerektiği varsayıldı. **İlk denemede doğrulanmalı.**
- Ağ girdisi 512×512 kare kırpımdır. Normal tahminleri FLAME koordinat sisteminde verilir, kamera uzayında değil.
- Kamera parametrelerinin FLAME mesh'e göre doğru yorumlanması için repodaki `scripts/viz_head_centric_cameras.py --DO_PROJECTION_TEST` referans alınır. Sözleşmedeki `cameras.json` dönüşümü buna göre yazılır.

**Ayar parametreleri:** `iters` / `global_iters` / `early_stopping_delta` (hız ↔ doğruluk), `uv_map_super` / `normal_super` / `sil_super` (kayıp ağırlıkları), `w_exp` / `w_shape` / `w_shape_general` (düzenlileştirme), `use_mouth_lmk`, `include_neck`.

---

## 5. Seviyeli teslim

| Seviye | Bitiş | İçerik | Kabul testi |
|---|---|---|---|
| **B‑L0** | 21:00 | Geliştirme setindeki 1 kişi (3 foto + varsa ±90°) çoklu fotoğraf modunda, **5050'de**; **süre ölçümü**; sözleşme çıktısı (mesh.npz + cameras.json) | Plan A'nın `eval/overlay` aracıyla bindirme doğru hizalanıyor |
| **B‑L1** | 02:00 | Video karelerinden 8–12 kare (keskinlik + açı çeşitliliği) klasöre eklenir (**+5**); ağırlık ayarı; kameralar 512 kırpımdan **orijinal çözünürlüğe** dönüştürülür (yoksa doku bulanık olur → A2 puanı düşer); ürün katmanına bağlanır | Ürün katmanında dokulu, araçları çalışan model |
| **B‑L2** | 07:00 | **Hız:** üç ayrı betik yerine **tek kalıcı Python süreci** (facer, PIPNet ve Pixel3DMM ağları bir kez yüklenir); MICA kapalı; `iters` / `global_iters` / `early_stopping_delta` taraması; görüntü sayısı azaltma. FastAPI uç noktası: fotoğraf girer, sözleşme klasörü çıkar | Kişi başı < 3 dk (+10), mümkünse < 1 dk |

### Görev dağılımı
**B1 (5050):**
- [ ] 15:30 WSL Ubuntu kurulumu, sürücü kontrolü
- [ ] cu128 uyarlaması (§3.2)
- [ ] 20:30 Git/Kalma‑2
- [ ] Geliştirme setinde B‑L0 / B‑L1 çalıştırmaları (yalnız 5050'de)
- [ ] Test günü üretimi

**B2 (Colab + Kaggle):**
- [ ] 15:30 Colab kurulumu, ağırlıkları indirip yedekleme
- [ ] 18:30 Git/Kalma‑1
- [ ] Takım fotoğraflarıyla parametre ayarı
- [ ] Kamera → sözleşme dönüşüm kodu
- [ ] Video kare seçimi
- [ ] B‑L2 kalıcı süreç ve hız taraması (Kaggle T4'te paralel)
- [ ] 07:00 sonrası README lisans tablosu

---

## 6. Pivot kuralları

| Durum | Karar |
|---|---|
| 18:30'da Colab'da da örnek çalışmıyor | 20:00'ye kadar ek süre. Yine olmazsa **B ekibi Plan A'ya katılır** (VGGT/L2, ek araçlar, sunum, değerlendirme) |
| Colab'da çalışıyor ama 20:30'da **5050'de çalışmıyor** | B1, **3070 #2'ye WSL Ubuntu kurar** ve README'deki CUDA 11.8 yolunu izler (3070 = sm_86, resmî olarak destekli). 3070 #2 bundan sonra A2 ile paylaşımlı kullanılır. 5050 Plan A'ya (cu128) geçer ve test günü Kişi 3'ü üretir |
| Hiçbir yerel makinede çalışmıyor | Plan B yalnız Colab'da yaşıyor demektir; KVKK yüzünden **karar ve test için kullanılamaz**. B ekibi Plan A'ya katılır |
| Çalışıyor ama > 10 dk | Yalnız **ağ tahminleri** (normal + UV haritası) kullanılır, Plan A'nın hızlı optimizasyonuna ek kayıp olarak verilir (hibrit) |
| 3–10 dk arası | Kişi 2/3 için ideal hat (10 dk sınırı, kalite ≥ 2/4 yeter) |
| < 3 dk ve kalite A'dan iyi | Kişi 1 adayı (karar §8) |

---

## 7. Ortak çıktı sözleşmesi (Plan A ile tek ortak nokta)

Plan B yalnızca **çekirdeği** üretir. Doku, burun araçları, arayüz ve dışa aktarma ("ürün katmanı") Plan A ekibinin yazdığı ortak koddur. Plan B çıktısı bu katmana takılır (`--core b`). Bu yüzden B ekibi arayüz yazmaz; bütün emeği modelin doğruluğuna ve hızına gider.

Bir kişi için üretilecek klasör:

```
out/<kisi_id>/core/
  mesh.npz        verts: (5023,3) float32 — FLAME kanonik uzayı (y yukarı, z öne), METRE
                  faces: (9976,3) int32 — FLAME şablonuyla aynı
  cameras.json    her girdi görüntüsü için:
                  { "image": "on.jpg", "width": W, "height": H,      # ORİJİNAL çözünürlük (512 kırpım değil!)
                    "K": [[fx,0,cx],[0,fy,cy],[0,0,1]],             # piksel cinsinden
                    "R": 3x3, "t": [3],                              # dünya→kamera (OpenCV: x sağ, y aşağı, z ileri)
                    "kind": "front|right45|left45|right90|left90|video" }
  meta.json       { "core": "B", "version": "...", "timings_s": {...},
                    "scale_source": "model", "warnings": [...] }
```

- **İlk saat doğrulaması (B1 + A1):** Pixel3DMM'in `FLAME2023_no_jaw` modeli ile Plan A'nın `FLAME 2023 Open` modeli **aynı 5023 vertex topolojisinde mi?** Farklıysa B çıktısı en yakın nokta eşlemesiyle aktarılır (1 saatlik iş).
- **Metrik ölçek:** FLAME yaklaşık metre biriminde çalışır, ama mm araçlarının doğruluğu için ürün katmanındaki iris ölçeği (`product/scale.py`) B çıktısına da uygulanır.
- **Repo:** Tek GitHub reposu. Plan B'nin dalı `core-b`. **`.gitignore`'da `data/`, `out/`, `*.jpg`, `*.mp4` bulunmalı.** Yüz fotoğrafları asla repoya girmez (KVKK).

---

## 8. Karşılaştırma ve karar protokolü (iki planda aynı)

**Girdiler:** Geliştirme setindeki **tüm** gönüllüler + 4 takım üyesi. İki çekirdek aynı fotoğraflarla çalıştırılır; Plan B'ninki **5050'de**. Ürün katmanı ortak olduğu için fark yalnız çekirdekten gelir.

| # | Ölçüm | Nasıl |
|---|---|---|
| 1 | **Süre** | Yüklemeden düzenlenebilir modele (ekran kronometresi) |
| 2 | **Sağlamlık** | Kaç kişide hatasız çıktı verdi (çökme = elenme riski) |
| 3 | **Burun siluet IoU** | ±45° ve ±90° görüşlerde render edilmiş burun maskesi ile fotoğraftaki burun maskesi |
| 4 | **Landmark hatası** | Piksel cinsinden, tüm görüşlerde |
| 5 | **mm hatası** | Kumpasla ölçülen kanat tabanı genişliği ve burun uzunluğu ile modeldeki ölçü |
| 6 | **Kör jüri simülasyonu** | Fotoğraf ile iki çekirdeğin render'ı aynı açılardan, **rastgele sırayla ve isimsiz**. Her takım üyesi A1–A5'i 0–4 puanlar |

**Karar formülü (07:00).** Her madde 0–4 puanlanıyor ve 8 puan değerinde, yani madde puanı × 2:

```
Beklenen puan = 2 × (A1 + A2 + A3 + A4 + A5 kör puan ortalamaları)   # en fazla 40
              + hız bonusu (<1 dk: 20, <3 dk: 10, <5 dk: 5)
```

- Toplamı yüksek olan çekirdek **Kişi 1** için kullanılır.
- Geliştirme setinde bir kez bile çökmüş çekirdek, çökme giderilip tekrar test edilmeden Kişi 1'e verilmez.
- Örnek: B, A'dan 3 benzerlik puanı iyi ama 2,5 dk sürüyorsa (+10) ve A <1 dk ise (+20), **A seçilir**. Bu yüzden B‑L2'deki hız çalışması kazanma şansı için kritik.

**Kaybeden çekirdeğin rolü:** Kişi 2/3 üretimi (+5 / kişi), Kişi 1 için sıcak yedek. Zaman kalırsa **hibrit:** Pixel3DMM'in normal/UV tahminleri Plan A optimizasyonuna ek kayıp olarak verilir.

---

## 9. Zaman çizelgesi (Plan B)

| Saat | B1 (5050) | B2 (Colab / Kaggle) | Kontrol |
|---|---|---|---|
| 15:30–17:30 | WSL Ubuntu + cu128 uyarlaması | Colab kurulumu, ağırlık yedekleme | 16:30 takım çekimi (§10) |
| 18:30 | | | **Git/Kalma‑1 (Colab)** |
| 20:30 | | | **Git/Kalma‑2 (5050)** → olmazsa §6 |
| 18:30–21:00 | Geliştirme setinde B‑L0 | Takım fotoğraflarıyla ayar, sözleşme dönüşümü | |
| 21:00 | | | **Kontrol‑1:** sözleşme formatında mesh |
| 21:00–02:00 | B‑L1 | Video kareleri, kamera → orijinal çözünürlük | |
| 02:00 | | | **Kontrol‑2:** ara kıyas |
| 02:00–07:00 | B‑L2 (5050'de hız) | Kalıcı süreç, parametre taraması (Kaggle) | |
| 07:00 | | | **NİHAİ KARAR** |
| 07:00–10:30 | Kaybedense: Kişi 2/3 hattını sağlamlaştır | README lisans tablosu (⚠️ NC işaretleri), sunum katkısı | |
| 10:30–11:30 | | | **Tam prova:** OBS + saniyeli saat, üç laptop paralel |
| 12:00 | | | Sürüm etiketi `v1.0`; **12:30 kod dondurma** |
| 12:30–13:00 | **B kazanırsa:** Kişi 1 → 5050. **A kazanırsa:** Kişi 3 → 5050 (B; B yerelde çalışmıyorsa A, cu128 ile) | — (Colab ve Kaggle **kullanılmaz**) | Her laptop kendi saatli ekran kaydı; 13:00'e kadar yükleme |

---

## 10. Veri (herkes, 16:30 civarı)

- **Geliştirme seti:** **yalnız 5050'de** işlenir. Colab ve Kaggle'a yüklenmez, repoya girmez, etkinlik sonunda silinir.
- **Takım çekimi** (raporun §4.1 protokolü): 4 kişi × (ön, sağ 45°, sol 45°, sağ 90°, sol 90°, 5–10 sn baş çevirme videosu). İyi ve eşit ışık, nötr ifade, alın açık, gözlüksüz. **Colab ve Kaggle'da yalnız bu fotoğraflar** kullanılır (takım üyelerinin rızasıyla).
  - **Kumpas veya cetvel ölçümü:** kanat tabanı genişliği, burun uzunluğu (nazion–uç), burun ucu çıkıklığı (yaklaşık) → `olcum.json`.
- Klasör yapısı: `data/<kisi_id>/{on,sag45,sol45,sag90,sol90}.jpg`, `video.mp4`, `olcum.json`

---

## 11. Rapora uygunluk (Plan B'nin sorumlu olduğu maddeler)

| Rapor maddesi | Plan B'deki karşılığı |
|---|---|
| F3 kişiye özgü kafa, **ortalama burun değil** | Piksel başı UV/normal ipuçlarıyla oturtma; `ignore_mica=True` (ortalama kimlik önseli kapalı) |
| F4 fotoğraftan doku | Kameralar orijinal çözünürlüğe dönüştürülür → ortak `texture_bake.py` keskin doku üretir |
| F13 video (+5) | Video kareleri çoklu fotoğraf setine eklenir (B‑L1) |
| Kişi 1 ≤ 10 dk (kırmızı çizgi) | Her çalıştırmada zaman aşımı; > 10 dk ise Kişi 1'e verilmez |
| Kişi 2 ve 3 (+10) | Kaybedersek paralel üretim hattı |
| Lisans beyanı (zorunlu) | Tüm NC bileşenler README'de ⚠️ ile işaretlenir |
| KVKK | Gönüllü verisi yalnız 5050'de; Colab ve Kaggle'da yalnız takım fotoğrafları |
| Donanım beyanı | "RTX 5050 laptop (üretim); Colab A100 ve Kaggle T4 yalnız takım fotoğraflarıyla deney için" |

---

## 12. Hemen şimdi

1. **B1:** 5050'de `wsl --install -d Ubuntu-22.04` başlat, Windows NVIDIA sürücüsünün sürümünü kontrol et.
2. **B2:** Colab A100'de kuruluma başla; Google Drive ağırlıklarını hemen indirip yedekle (5050 kurulumunda da gerekecek).
3. **FLAME dosyaları:** A1'den al (FLAME 2023 + FLAME 2020).
4. **16:30:** 20 dakikalık takım çekimi ve kumpas ölçümü (Plan A ekibiyle birlikte).
