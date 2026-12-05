# PLAN A — FLAME‑Fit (Hızlı ve kontrollü çekirdek)

> **Ekip:** A1 (bu bilgisayar, RTX 3070 #1, Claude ile) + A2 (RTX 3070 #2) · Her ikisi Windows
> **Kod dondurma:** 6 Aralık 12:30 · Hazırlanma: 5 Aralık 2026, 15:24
> Paralel yürüyen diğer plan: `plan_b_pixel3dmm.md` (Pixel3DMM + VGGTFace). Ayrıntılı gerekçeler: `arastirma_raporu.md`, `plan_karsilastirma.md`.
> **Güncelleme:** Plan C rehberinin iyi mühendislik pratikleri eklendi: veriyle tanımlı araçlar, mm testleri, vertex seçme aracı, karar günlüğü, kapı etiketleri, test günü kontrol listesi (§5.1, §5.2, §6, §7.1).
> **Güncelleme 2 (5 Aralık):** Plan B artık yalnız Colab A100 + Kaggle T4 kullanıyor (5050 ve WSL yok). Takım kararıyla geliştirme seti Plan B için buluta yüklenebilir. Etkilenen yerler: §2 paylaşım notu, §5 çapraz platform notu, §5.3, §7, §7.1, §8 hibrit, §9, §10.
> **Uygulamaya hazırlık (5 Aralık):** Bu bilgisayarın ortamı doğrulandı ve kurulum komutları yazıldı (§1.1). Dosya kaynakları ve lisansları kontrol edildi (§1). Girdi düzeltme, rasterleştirme, FLAME yükleme ve odak başlatma kararları alındı (§3). API sözleşmesi (§5.3) ve 12 aracın tam tablosu (§5.1) eklendi. Başlangıç kontrol listesi §12'de.

---

## 1. Amaç ve yaklaşım

İki ekip iki farklı 3D yüz çekirdeği geliştiriyor. 07:00'deki ölçümle daha doğru (benzerlik + hız) olan Kişi 1 için seçilecek. Diğeri Kişi 2/3 üretimine ve yedek olarak ayrılacak, yani emek boşa gitmeyecek.

**Plan A'nın fikri:** FLAME kafa şablonu (sabit topoloji, 5023 vertex), yüz noktaları + siluet + (isteğe bağlı) nokta bulutuyla **kendi optimizasyonumuzla** fotoğraflara oturtulur. Ardından burun bölgesi profil ve çapraz fotoğraflara göre ayrıca inceltilir.

**Neden güveniyoruz:** Kullanılan her model yıllardır sahada.

| Bileşen | Görev | Olgunluk | Lisans |
|---|---|---|---|
| MediaPipe Face Landmarker (`face_landmarker.task`) | 478 nokta + iris, poz ve kalite kontrolü | Google, 2019'dan beri üretimde | Apache 2.0 |
| BiSeNet face parsing ([face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch), `79999_iter.pth`, PyTorch ile) | ten, burun, saç, kulak maskeleri | 2019'dan beri çok yaygın | Kod MIT; eğitim verisi CelebAMask‑HQ → **NC, README'de ⚠️** |
| FLAME 2023 Open | kafa şablonu | FLAME 2017'den beri standart | CC‑BY‑4.0 |
| MediaPipe→FLAME nokta eşlemesi | landmark kaybı | L0: [metrical-tracker](https://github.com/Zielon/metrical-tracker) `flame/mediapipe/mediapipe_landmark_embedding.npz` (MICA ekibi) | **NC ⚠️** (Max Planck araştırma lisansı). L1'de lisansı temiz kendi eşlememizle değiştirilir (§3) |
| VGGT‑1B (L2, isteğe bağlı) | kamera + nokta bulutu | CVPR 2025 En İyi Makale, yaygın | Kod ticari kullanıma açık; ağırlık: Commercial (form) veya NC |
| PyTorch, OpenCV, trimesh, numba, FastAPI, Three.js | altyapı | — | BSD / Apache / MIT |

**BiSeNet ayrıntıları (doğrulandı):**
- Ağırlık Google Drive'da, `gdown` kota hatası verebilir. 15:30'da indirilip yedeklenir.
- Girdi 512×512, ImageNet normalizasyonu.
- Sınıflar: 0 arka plan, 1 ten, 2–3 kaş, 4–5 göz, 6 gözlük, 7–8 kulak, 9 küpe, 10 **burun**, 11 ağız, 12–13 dudak, 14 boyun, 15 kolye, 16 giysi, 17 saç, 18 şapka.
- **Dikkat:** model kurulurken ResNet18 ImageNet ağırlığını internetten indirir. Test günü internetsiz çalışması için bu dosya ilk kurulumda önbelleğe alınır (`TORCH_HOME`, §1.1). Ya da bu satır kapatılır; tam ağırlık zaten üzerine yükleniyor.
- ONNX'e çevrilmez; `onnxruntime-gpu` ve CUDA DLL uyumsuzluğu riski böylece ortadan kalkar.

**Güçlü yanları:** hız (hedef < 1 dk → **+20**), Windows'ta doğrudan çalışır, mm ölçeği ve burun üzerinde tam kontrol, lisansı temiz (Pro Sicht'in ürün hakkı için artı).
**Zayıf yanı:** kalite bizim kodumuza bağlı. Bu riski kademeli teslim (§4) azaltır.

**Kurulum kararı:** nvcc, conda ve WSL **gerekmez**. PyTorch pip wheel kendi CUDA'sını getirir. Bu bilgisayarda CUDA toolkit ve conda yok; en hızlı başlanacak yol bu. Özel CUDA eklentisi (nvdiffrast, pytorch3d) kullanılmaz.

### 1.1 Ortam (bu bilgisayarda 5 Aralık'ta kontrol edildi)

| Öğe | Durum |
|---|---|
| GPU | RTX 3070 Laptop, 8 GB, sürücü 621.47 (CUDA 12.x wheel'leri için yeterli) |
| Python | 3.11.9 (`py -3.11`). MediaPipe ve PyTorch 3.11'i destekliyor |
| Node.js / npm | 24.21 / 11.19 (Vite, vitest için hazır) |
| git | 2.56 |
| RAM / boş disk | 15,7 GB / 127 GB |
| ffmpeg | **Yok.** Gerek yok; video OpenCV ile okunur. Gerekirse `imageio-ffmpeg` (pip) |
| Kullanıcı klasörü | `C:\Users\MSİ` → **ASCII olmayan "İ" harfi** içeriyor. Bazı kütüphaneler önbelleği buraya yazıp sorun çıkarabilir. Önbellekler proje klasörüne alınır (aşağıda) |

**Kurulum (PowerShell, proje klasöründe):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:TORCH_HOME = "C:\marmara hackathon\.cache\torch"; $env:HF_HOME = "C:\marmara hackathon\.cache\hf"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install mediapipe opencv-python numpy scipy trimesh numba pillow pillow-heif xatlas fastapi "uvicorn[standard]" python-multipart pytest
```
- `TORCH_HOME` ve `HF_HOME` kalıcı yapılır (`setx`) ve `scripts/env.ps1` içine yazılır. A2'nin makinesinde de proje yolu ASCII olmalı.
- Kurulumdan sonra `pip freeze > requirements.txt`. İki 3070 aynı dosyadan kurulur.
- **Smoke test (17:30 kapısından önce):**
  - `torch.cuda.is_available()` ve bf16 matris çarpımı çalışıyor
  - MediaPipe bir fotoğrafta 478 nokta veriyor
  - BiSeNet burun maskesi çıkarıyor
  - FLAME yükleniyor ve 5023 vertex veriyor
- **Web:** `web/` içinde `npm create vite@latest` (vanilla JS), `npm i three jspdf`, `npm i -D vitest`. `npm run build` çıktısı (`web/dist`) FastAPI tarafından sunulur.

---

## 2. Makine ve kişi dağılımı

| Kişi | Makine | Ana iş |
|---|---|---|
| **A1 + Claude** | Bu bilgisayar (3070 #1) | Çekirdek A, doku pişirme, burun araçlarının tanımı, ağırlıkları ve testleri (§5.1), GLB dışa aktarma, karşılaştırma araçları (`eval/`) |
| **A2** | 3070 #2 | Three.js arayüzü (raporun tüm C maddeleri), yükleme ekranı, F2 uyarıları; Plan A'yı ikinci makinede paralel test; test günü Kişi 2 üretimi |

**Ürün katmanı Plan A ekibinin sorumluluğunda ve iki plan için ortak:** doku, burun araçları, arayüz, dışa aktarma. Plan B ekibi aynı katmana kendi çekirdeğini takar (§5).

**Plan B'nin makineleri:** Plan B yalnız Colab A100 ve Kaggle T4 kullanır; yerel GPU'su yok. İki 3070 Plan A'nındır ve paylaşılmaz. Test günü B kazanırsa Kişi 2 ve 3'ü yine bu iki 3070 Plan A ile üretir; A kazanırsa Kişi 3'ü Plan B Colab'da üretir.

**Uyku vardiyası:** A2 02:00–04:00, A1 04:00–06:00. Aynı anda uyunmaz.

---

## 3. Hat (pipeline)

0. **Girdi düzeltme (`product/inputs.py`, iki çekirdek için ortak):**
   - Telefon fotoğrafının EXIF yönü uygulanır (`ImageOps.exif_transpose`). Yapılmazsa yan yatmış görüntü işlenir.
   - HEIC/HEIF (iPhone) `pillow-heif` ile açılır.
   - Hepsi PNG olarak `out/<kisi_id>/inputs/` altına yazılır. Adlar sıralamayı belirler: `00_on.png`, `01_sag45.png`, `02_sol45.png`, `03_sag90.png`, `04_sol90.png`, video kareleri `10_f00.png` …
   - Video OpenCV ile okunur (döndürme meta verisi OpenCV'de otomatik uygulanır; ilk videoda kontrol edilir). Kare seçimi `product/frames.py`'de (§5).
1. **Yükleme + F2 (`product/quality.py`):** MediaPipe ile şunlar kontrol edilir:
   - yüz var mı ve yüzün kadrajdaki büyüklüğü
   - yaw açısı (0°/±45°/±90°) doğru alanda mı; **işareti** doğru mu (sağ/sol karışması)
   - bulanıklık (yüz kırpımında Laplacian varyansı), ışık (histogram)
   - Eşikler geliştirme setinde ayarlanır. Zorunlu 3 fotoğrafın birinde yüz yoksa iş başlamaz; diğer sorunlar uyarı verir ama üretim sürer (test sırasında hat durmaz).
2. **Maskeler:** BiSeNet ile burun, ten, saç ve kafa siluet maskeleri.
3. **Başlatma:** landmark'lardan kapalı formda kafa pozu (Procrustes/PnP) ve odak.
   - **Odak:** EXIF'te 35 mm eşdeğer odak varsa `fx = f35 / 36 × max(W, H)`. Yoksa telefon ana kamerası varsayılır (f35 ≈ 26 mm).
   - Aynı telefondan gelen fotoğraflarda odak ortak tutulur ve önselle birlikte optimize edilir.
4. **FLAME oturtma (tek şekil, çok görüş):** şekil β (önce 100, sonra 300 bileşen), ifade ≈ 0, görüş başına poz, ortak odak. Kayıplar: landmark izdüşüm hatası + **siluet kontur chamfer** (diferansiyel rasterleştirici gerekmez) + şekil önseli.
   - **FLAME modeli:** çene ve boyun pozu sıfır, ifade nötr olduğu için LBS gerekmez. Model doğrusal: `v = şablon + shapedirs·β (+ exprdirs·ψ)`. `product/flame_io.py` yazılır; `smplx` gibi ek paket kullanılmaz.
   - **pkl yükleme tuzağı:** FLAME pkl dosyaları `chumpy` nesneleri içerebilir ve chumpy yeni numpy ile kurulamaz. pkl, sahte bir `chumpy` sınıfıyla (özel Unpickler) açılıp bir kez `assets/flame/flame2023_open.npz` olarak kaydedilir. chumpy kurulmaz.
   - **Landmark'lar:** yalnız iç yüz noktaları (göz, kaş, burun, dudak) kullanılır. Çene kontur noktaları görüşe göre kaydığı için kullanılmaz; kontur siluet kaybıyla gelir.
   - **Eşleme dosyası:** L0'da metrical-tracker'ın `mediapipe_landmark_embedding.npz` dosyası (NC ⚠️). L1'de lisansı temiz kendi eşlememizle değiştirilir: MediaPipe'ın `canonical_face_model.obj` dosyası (Apache 2.0) ~10 elle seçilen ortak noktayla FLAME ortalama yüzüne hizalanır (Umeyama). Her MediaPipe noktası en yakın FLAME üçgenine izdüşürülür; barisentrik koordinatlar kaydedilir.
5. **Burun inceltme:** burun bölgesinde vertex ofsetleri. Kısıtlar: ±45°/±90° burun profil konturu, önden kanat genişliği, Laplace düzgünlüğü. Profil fotoğrafı varsa güçlü kısıt olarak kullanılır (A3 puanını belirler).
6. **Metrik ölçek:** iris çapı 11,7 mm → model birimi gerçek mm olur.
7. **(L2) VGGT:** kafa kırpılmış görüntülerden nokta bulutu → yüzey kaybı. `product/frames.py`'nin seçtiği 6–10 video karesi geometride ve dokuda kullanılır (**+5**).
8. **Ürün katmanı:** doku pişirme (görünürlük ağırlıklı + renk eşitleme + çok bantlı harmanlama) ve dokulu GLB. Burun araçları tarayıcıda uygulanır. Araç tanımları `assets/tools.json` dosyasında, ağırlıklar şablonda bir kez hesaplanır (§5.1).
   - **Rasterleştirme (`product/raster.py`):** nvdiffrast ve pytorch3d olmadığı için numba ile basit bir CPU üçgen rasterleştirici yazılır. İki iş yapar: (1) UV uzayında her texel'in üçgeni ve barisentrik koordinatı, (2) her kamera için derinlik tamponu (görünürlük testi). 10k üçgen için saniyenin altında beklenir. `eval/` bindirme ve siluet render'ları da bunu kullanır. Windows ve Linux'ta aynı çalışır.
   - **UV düzeni:** FLAME'in UV koordinatları (`head_template.obj` içindeki vt/ft) FLAME sitesindeki "texture space" dosyasından gelir. FLAME 2023 Open zip'inde UV olup olmadığı indirmede kontrol edilir. Hiçbiri yoksa yedek: FLAME şablonu bir kez `xatlas` (MIT) ile açılır ve `assets/flame/uv.npz` olarak kaydedilir. Topoloji aynı kaldığı için her kişide aynı UV kullanılır.
   - **Eksen:** FLAME kanonik uzayı (y yukarı, kişi +z'ye bakıyor, metre) glTF'in eksenleriyle aynı. GLB'ye dönüşüm gerekmez.

**Hız tekniği:** tüm ağlar sunucu açılışında GPU'ya yüklenip ısıtılır (süre yüklemeyle başlar, model yüklemeyle değil). bf16, kafa kırpma, iyi başlatma ve az iterasyon. Model ve 6 temel araç hazır olunca ekrana gelir; ek araçlar arka planda tamamlanır. **Beklenen süre: 10–25 sn** (ilk saatlerde ölçülecek).

---

## 4. Seviyeli teslim (her seviye kendi başına teslim edilebilir)

| Seviye | Bitiş | İçerik | Kabul testi |
|---|---|---|---|
| **L0** | 21:00 | Landmark ile oturtma, ağırlıklı ortalama doku, GLB, döndürülebilir görüntüleyici | Geliştirme setindeki 1 kişide dokulu kafa < 30 sn |
| **L1** | 02:00 | Siluet + burun inceltme, iris ölçeği, çok bantlı doku, 6 temel araç (`tools.json` + jeodezik ağırlıklar, tarayıcıda), 6 görünüm, yan yana + perde, geri al/sıfırla, GLB + JSON dışa aktarma | Profil bindirmede burun çizgisi örtüşüyor; tüm F1–F12 çalışıyor; **6 temel aracın mm/derece testleri yeşil** |
| **L2** | 07:00 | VGGT + video, 6 ek araç (`tools.json`'a ekleme), ölçüm çizgileri, fark haritası, pafta, kronometre, mobil | Videolu ve videosuz kıyas görseli; < 60 sn; 12 aracın testleri yeşil |

---

## 5. Ortak çıktı sözleşmesi (Plan B ile tek ortak nokta)

Ürün katmanı girdileri bir kez düzeltir (§3 adım 0). Her çekirdek bu düzeltilmiş görüntüleri okur ve bir kişi için şu klasörü üretir; ürün katmanı yalnızca bunu okur:

```
out/<kisi_id>/inputs/          (ÜRÜN KATMANI yazar, çekirdekler okur)
  00_on.png, 01_sag45.png, 02_sol45.png, [03_sag90.png, 04_sol90.png], [10_f00.png …]
                  EXIF yönü düzeltilmiş PNG'ler; ad sırası = görüş sırası
  inputs.json     her görüntü için: orijinal dosya adı, W, H, kind, MediaPipe yaw, EXIF f35 (varsa)
out/<kisi_id>/core/            (ÇEKİRDEK yazar)
  mesh.npz        verts: (5023,3) float32 — FLAME kanonik uzayı (y yukarı, z öne), METRE
                  faces: (9976,3) int32 — FLAME şablonuyla aynı
  cameras.json    her girdi görüntüsü için:
                  { "image": "00_on.png", "width": W, "height": H,  # inputs/ içindeki görüntünün TAM çözünürlüğü
                    "K": [[fx,0,cx],[0,fy,cy],[0,0,1]],             # piksel cinsinden
                    "R": 3x3, "t": [3],                              # dünya→kamera (OpenCV: x sağ, y aşağı, z ileri)
                    "kind": "front|right45|left45|right90|left90|video" }
  meta.json       { "core": "A|B-P|B-V|H", "version": "...", "timings_s": {...},
                    "scale_source": "iris|model", "warnings": [...] }
```

`core` alanı: `A` = Plan A, `B-P` = Pixel3DMM, `B-V` = VGGTFace + tam kafa tamamlama, `H` = hibrit (Plan B §8).

Ürün katmanı (Plan A ekibi yazar, 21:00'de v0 repoda):

```
product/inputs.py            girdi düzeltme: EXIF yönü, HEIC, PNG, adlandırma (A2)
product/quality.py           F2 kalite ve poz kontrolü, Türkçe uyarı kodları (A2)
product/frames.py            video kare seçimi: netlik + yaw çeşitliliği, 6–10 kare (B2 yazar, iki çekirdek kullanır)
product/flame_io.py          FLAME yükleme (chumpy'siz), doğrusal model, maskeler, UV (A1)
product/raster.py            numba CPU rasterleştirici: UV ve derinlik tamponu (A1)
product/texture_bake.py      görüntüler + maskeler + cameras.json + mesh → UV doku (2048²)
product/export_glb.py        dokulu GLB (düzenlenmemiş model)
product/scale.py             iris ile metrik ölçek doğrulama
product/server.py            FastAPI: API (§5.3) + web/dist; --core seçimi
core_a/                      Plan A çekirdeği (core-a dalı)
core_b/                      Plan B çekirdeği ve dönüştürücüler (core-b dalı)
third_party/                 Pixel3DMM, VGGTFace, VGGT klonları; gitignore'da, commit numaraları README'de
tools/vertex_picker.html     FLAME şablonunda anatomik nokta seçme aracı → assets/template/anchors.json
tools/build_regions.py       araç başına vertex ağırlıkları (jeodezik + smoothstep), şablonda BİR KEZ
                             → assets/template/regions.json
assets/tools.json            12 aracın tanımı (veri, kod değil)
web/                         Three.js arayüzü; web/src/tools.js araçları uygular, web/tests/ (vitest)
eval/                        karşılaştırma araçları (§8)
scripts/run_test_person.ps1  test günü tek komut: girdi klasörü → model.glb + changes.json
PROJECT_CONTEXT.md           AI'ya her oturumda verilen bağlam (§5.2)
docs/decisions.md            karar günlüğü
docs/benchmark.md            aşama başına süre ve tepe VRAM, makine başına
```

Çekirdek seçimi tek bir ayardır: `--core a|b-p|b-v|h`.

> Şablon dosyaları `assets/` altında, `data/` altında **değil**. `data/` yüz fotoğrafları için ayrıldı ve `.gitignore`'da.

> **Ürün katmanı hem Windows'ta hem Linux'ta (Plan B'nin Colab'ı) çalışmalı:** yollar `pathlib` ile, Windows'a özgü kütüphane yok, numba ve OpenCV iki tarafta da var. Plan B'nin sunucusu Colab'da aynı `product/server.py` ile, Colab'ın kendi Python'unda çalışır; Plan B çekirdeği ayrı bir süreçten (`core_b/worker.py`, Python 3.9 ortamı) çağrılır (Plan B §3.7). Ek seçenek `--core-dir <klasör>`: bulutta üretilmiş bir `core/` klasörünü yerelde doku ve araçlara bağlar (Plan B'nin defter yedeği).

**Repo:** Tek GitHub reposu (teslimde de istenir).
- Dallar: `main` (ürün katmanı + sözleşme), `core-a`, `core-b`.
- **`.gitignore`'da `data/`, `out/`, `*.jpg`, `*.jpeg`, `*.png` (`web/` ve `docs/` dışında), `*.heic`, `*.mp4`, `*.mov`, `.cache/`, `.venv/`, `third_party/`, ağırlıklar (`assets/weights/`) ve FLAME model dosyaları (`assets/flame/`) bulunmalı.** Yüz fotoğrafları asla repoya girmez (KVKK). FLAME ve ağırlıklar README'deki indirme adımıyla gelir.
- **Her geçilen kapıda `git tag`:** `a-g1`, `a-l0`, `a-l1`, `a-l2`, en sonda `v1.0-freeze`. Bir sonraki seviye bozulursa son etikete dönülür.

### 5.1 Burun araçları: veriyle tanımlı, tarayıcıda uygulanır (Plan C'den)

**Neden:**
- Topoloji sabit (5023 vertex) ve her çekirdek aynı topolojiyi veriyor. Bu yüzden anatomik noktalar ve ağırlıklar **şablonda bir kez** hesaplanır; her kişide yeniden hesaplanmaz.
- Düzenleme tarayıcıda anlık olur, sunucuya gidip gelmez.
- Araçlar koddan ayrı bir dosyada durduğu için aralık ve birimler tek yerden kontrol edilir.

**`assets/tools.json` şeması** (Plan C §11.2):
- Alanlar: `id`, `label_tr`, `level` (temel | ek), `unit` (mm | deg | %), `min`, `max`, `default`, `type`, `direction`, `symmetric`, `anchors`, `pivot`, `reference_view`, `measure`.
- Birim ve aralıklar **raporun araç tablosundan birebir** alınır.
- Kaydırıcılar bu dosyadan otomatik üretilir.

**12 aracın tanımı** (birim ve aralık rapordan; tür, bölge ve ölçüm bizim kararımız):

| # | id | Araç | Birim, aralık | Tür | Yön / pivot (+ değer ne yapar) | Çekirdek bölge (w = 1) | Ölçüm (Δ = kaydırıcı) | Kamera (F7) |
|---|---|---|---|---|---|---|---|---|
| 1 | `dorsum_hump` | Burun sırtı kemeri | mm, −4 / +2 | öteleme | +z: kemer artar | rinion çevresi; nazion ve supratipte söner | rinion'un z yer değiştirmesi | sağ profil |
| 2 | `tip_projection` | Burun ucu çıkıklığı | mm, ±4 | öteleme | +z: uç öne çıkar | uç lobülü (pronasale, tip_L/R) | pronasale'nin z yer değiştirmesi | sağ profil |
| 3 | `tip_rotation` | Burun ucu kalkıklığı | °, ±15 | x ekseninde dönme | pivot: alar_crease orta noktası, x = 0; +: uç kalkar | uç, kolumella, infratip | orta düzlemde subnasale→pronasale açısı | sağ profil |
| 4 | `tip_width` | Burun ucu genişliği | mm, −3 / +1 | simetrik genişlik | x: uç genişler | uç lobülü | tip_L–tip_R mesafesi | ön |
| 5 | `alar_base_width` | Kanat tabanı genişliği | mm, −4 / +2 | simetrik genişlik | x: taban genişler | kanat tabanı (alar_base_L/R) | alar_base_L–alar_base_R mesafesi | alt |
| 6 | `dorsum_width` | Burun sırtı genişliği | mm, ±2 | simetrik genişlik | x: sırt genişler | sırt şeridi (dorsum_L/R) | dorsum_L–dorsum_R mesafesi | ön |
| 7 | `radix` | Burun kökü | mm, ±3 | öteleme | +z: kök yükselir | nazion çevresi | nazion'un z yer değiştirmesi | sağ profil |
| 8 | `nose_length` | Burun uzunluğu | mm, ±5 | öteleme | nasion→pronasale birim vektörü (kişide hesaplanır): +: burun uzar | alt burun (uç, kolumella, kanat ucu) | nasion–pronasale mesafesi | sağ profil |
| 9 | `columella_show` | Delikler arası köprü | mm, ±3 | öteleme | −y: +: kolumella aşağı iner, yandan daha görünür | kolumella | columella_mid'in −y yer değiştirmesi | sağ profil |
| 10 | `alar_flare` | Kanat açıklığı | mm, ±2 | simetrik genişlik | x: +: kanatlar dışa açılır | kanat lobülü (alare_L/R) | alare_L–alare_R mesafesi | alt |
| 11 | `deviation` | Eğrilik düzeltme | %, 0–100 | yüzde | ayna simetriğine doğru: `d = (değer/100)·w·(s(p) − p)`, `s(p)` = vertex ile ayna eşinin yansımasının ortalaması | tüm burun (`nose` maskesi) | orta çizgi noktalarının ortalama \|x\| sapması değer % kadar azalır | ön |
| 12 | `supratip` | Uç üstü çukurluğu | mm, ±2 | öteleme | −z: +: çukurluk derinleşir | supratip | supratip'in −z yer değiştirmesi | sağ profil |

- İşaret kuralı (+ değerin anlamı) `docs/decisions.md`'ye yazılır ve arayüzde kaydırıcının iki ucunda Türkçe etiketle gösterilir (ör. "kemer azalır ↔ artar").
- 11. araç için ayna eşleri (`assets/template/mirror.json`) `build_regions.py` içinde bir kez bulunur: şablon x'te yansıtılır, en yakın vertex eşlenir.
- Kamera sütunu F7'nin birincil görünümüdür. Raporda ikinci görünüm de yazan araçlarda (ör. uç çıkıklığı: profil, alt) arayüzde ikinci görünüm düğmesi öne çıkarılır.

**Deformasyon (araçlar toplamsal ve birbirinden bağımsız):** `p' = p + Σ d_t(p)`

| Tür | Formül | Not |
|---|---|---|
| Öteleme (mm) | `d = (değer / 1000) · w(p) · yön` | Model birimi metre |
| Simetrik toplam genişlik (mm) | `d_x = sign(p_x) · (değer / 1000) / 2 · w(p)` | Her yarı değerin yarısı kadar; "genişlik −3 mm" iki nokta arasını gerçekten 3 mm daraltır. Orta düzlem x = 0 |
| Dönme (°) | `θ(p) = değer · w(p)`, pivot etrafında x ekseninde | |
| Yüzde (eğrilik düzeltme) | Orta çizgiden sapma `değer %` kadar azalır | |

- Her adımda normaller yeniden hesaplanır. UV sabit olduğu için doku geometriyle birlikte hareket eder.
- **mm doğruluğu için şart:** ölçüm noktaları aracın çekirdek bölgesinde olmalı (`w = 1`). Değilse kaydırıcı 2 mm derken ölçü 2 mm çıkmaz.
- mm'ler iris ölçeğiyle (`product/scale.py`) **gerçek** mm'ye bağlıdır. Plan C'de bu yok; jürinin 5. sorusuna bizim güçlü cevabımız bu.

**Burun ucu kalkıklığı (Plan C'deki hata düzeltildi):**
- Plan C'de pivot rinion. Bu anatomik olarak yanlış: bütün alt burnu döndürür ve sırtta kırılma oluşturur.
- **Pivot:** iki alar kıvrım noktasının (`alar_crease_L/R`) orta noktasının orta düzleme (x = 0) izdüşümü, subnazale yakını. Dönme ekseni x.
- **Ağırlık bölgesi:** uç, kolumella ve infratip. Sırt dahil değil, supratipte söner. `pronasale` ve `subnasale` çekirdek bölgede (`w = 1`).
- **Ölçüm:** orta düzlemde `subnasale → pronasale` vektörünün açısı (Δ = kaydırıcı değeri). Bilgi olarak nazolabial açı da gösterilir.

**Ağırlıklar (`tools/build_regions.py`):**
- Şablonun kenar grafında Dijkstra ile jeodezik mesafe hesaplanır.
- Çekirdek bölgede `w = 1`; iç yarıçaptan dış yarıçapa smoothstep ile 0'a iner. FLAME'in `nose` maskesi bölgeyi sınırlar.
- **Kabul:** her aracın ağırlık haritası renklendirilerek görülür; burnu kaplıyor ve kenarda yumuşakça sönüyor.
- Biharmonik ağırlıklara yalnız testlerde basamak görülürse geçilir (L2).

**Anatomik noktalar (`tools/vertex_picker.html`):**
- Three.js ile FLAME şablonu gösterilir. Tıklanan vertex'in numarası ve koordinatı panele yazılır; isim seçilip `anchors.json`'a kaydedilir. Noktalar uydurulmaz, araçla bir kez seçilir.
- **Noktalar:** nasion, rhinion, supratip, pronasale, tip_L/R, dorsum_L/R, columella_mid, subnasale, alare_L/R, alar_base_L/R, alar_crease_L/R, nostril_center_L/R, endocanthion_L/R, labrale_superius, cheilion_L/R, menton.
- **Bölge:** `nostril` (burun deliği içi). Plan B'nin VGGTFace tamamlaması da bunu kullanır.
- **Kabul:** L/R çiftleri x ekseninde yaklaşık ayna.

**Testler (`web/tests/`, vitest; aynı mantık Python'da pytest ile):**
- Her araç için kaydırıcı ±X → ölçülen Δ ≈ X (mm veya derece), tolerans %1.
- Simetrik araçlarda sağ ve sol yer değiştirme eşit.
- Aralık uçlarında NaN yok, ters dönmüş üçgen yok, en küçük üçgen alanı > 0.
- Komşu vertex'ler arası yer değiştirme farkı eşiğin altında (basamak yok).
- 5k vertex için güncelleme < 5 ms.
- **Bu testlerin çıktısı sunumda gösterilir.** Jürinin "mm doğru uygulandı mı?" sorusuna kanıt budur.

**Değişiklik JSON'u (F12):**
```json
{ "version": 1, "model": "kisi1_before.glb",
  "units": {"length": "mm", "angle": "deg"},
  "changes": [{"tool": "dorsum_hump", "value": -2.0, "unit": "mm"}],
  "created_at": "ISO-8601" }
```
Düzenlenmiş model tarayıcıdan `GLTFExporter` ile dışa aktarılır.

### 5.2 Çalışma düzeni (Plan C'den)
- **`PROJECT_CONTEXT.md`:** AI'ya her oturumda verilen tek sayfa. İçinde hedef, yasaklar (2D rötuş, dokusuz mesh, ücretli API), hız hedefi, birimler (model metre, kaydırıcı mm), eksenler (x sağ, y yukarı, z ileri), kamera konvansiyonu (OpenCV), donanım ve "mevcut durum" satırı var. Her kapıda güncellenir.
- **`docs/decisions.md`:** her karar tarih ve gerekçesiyle. Örnekler: sağ/sol tanımı, kapı sonuçları, 00:00 B iç kararı, 07:00 kararı, pivotlar. Jüri "neden bu seçim, başka ne denendi?" diye sorduğunda cevap buradan çıkar.
- **`docs/benchmark.md`:** her çekirdek için aşama başına süre ve tepe VRAM, makine başına (3070, A100, L4, T4).

### 5.3 Arayüz ↔ sunucu API sözleşmesi (A2 arayüzü buna göre ve sahte sunucuyla yazar)

```
POST /api/reconstruct        multipart: front, right45, left45 (zorunlu); right90, left90, video (isteğe bağlı)
                             → { "job_id": "..." }
GET  /api/jobs/{id}          → { "status": "queued|running|done|error",
                                 "stage": "kalite|kareler|cekirdek|doku|disa_aktarma",
                                 "progress": 0.0–1.0, "elapsed_s": 12.3,
                                 "warnings": [{ "code": "blurry", "image": "right45", "message_tr": "..." }] }
GET  /api/jobs/{id}/model.glb   dokulu, düzenlenmemiş model (FLAME kanonik uzayı, metre)
GET  /api/health                modeller yüklü ve ısınmış mı
```
- **Uyarı kodları:** `no_face`, `face_too_small`, `blurry`, `too_dark`, `too_bright`, `wrong_pose`, `left_right_swapped`. Türkçe metinler `product/quality.py` içinde tek yerde.
- **Süre:** `elapsed_s` yükleme bittiği an başlar (`upload_done`). Arayüzdeki kronometre bunu gösterir (F18).
- **Tek adres:** FastAPI `web/dist`'i de sunar (`http://localhost:8000`). CORS ve ikinci sunucu gerekmez; test günü tek komutla açılır.
- **Ön yüz varlıkları:** `assets/tools.json`, `assets/template/anchors.json`, `regions.json`, `mirror.json` statik olarak sunulur. Topoloji sabit olduğu için kişiye özel ek dosya gerekmez.
- **Plan B:** Sunucusu Colab'da aynı API ile çalışır; laptop tarayıcısı cloudflared tüneliyle bağlanır (Plan B §3.7). Bu yüzden arayüz API'ye **göreli yolla** (`/api/...`) gider, `localhost` adresini koda yazmaz.

---

## 6. Görev listesi

### A1 + Claude (bu bilgisayar)
- [ ] 15:30 **FLAME hesabı aç** (flame.is.tue.mpg.de; kaydı sen yapmalısın). İndirilecekler:
  - FLAME 2023 Open
  - vertex maskeleri (`FLAME_masks.pkl`)
  - texture space (UV'li `head_template.obj`)
  - FLAME 2023 ve FLAME 2020 (Plan B‑P için)

  Zip'ler açılınca içerik `docs/decisions.md`'ye yazılır: pkl'de chumpy var mı, UV ve maskeler hangi dosyada. Dosyalar A2'ye USB veya takım diskiyle, Plan B'ye Google Drive'daki özel klasörle verilir.
- [ ] 15:30 Repo iskeleti, `.gitignore`, `PROJECT_CONTEXT.md`, `docs/decisions.md` (ilk iş, 10 dk)
- [ ] 15:30 Ortam: §1.1'deki komutlar, önbellek ortam değişkenleri, smoke test
- [ ] 15:30 Ağırlıkları indir, `assets/weights/` altına koy ve USB'ye yedekle:
  - MediaPipe `face_landmarker.task`
  - BiSeNet `79999_iter.pth` (Google Drive) + ResNet18 ImageNet ağırlığı (önbelleğe)
  - metrical-tracker `mediapipe_landmark_embedding.npz`
- [ ] 16:00 VGGT ağırlık indirmesini arka planda başlat (~5 GB); A2 ile USB veya takım diskiyle paylaş (Plan B kendi kopyasını doğrudan Colab'a indirir)
- [ ] 17:30 **Git/Kalma‑1:**
  - `product/flame_io.py`: FLAME chumpy'siz yükleniyor, 5023 vertex
  - MediaPipe noktaları şablona izdüşüyor
  - FLAME şablonu `template.glb` olarak dışa aktarıldı (vertex seçme aracı için A2'ye)
- [ ] 17:30–21:00 `product/raster.py` (UV + derinlik tamponu) ve `product/server.py` v0 (API §5.3, tek çekirdekle)
- [ ] 21:00 L0 + `product/` v0 + sözleşme belgesi repoda (**Kontrol‑1**)
- [ ] 21:00 `eval/` v0: render/fotoğraf bindirme + burun siluet IoU. B ekibi 21:00'de ve 00:00 iç kararında kullanır
- [ ] 21:00–02:00 `tools/build_regions.py` + `assets/tools.json` (6 temel araç) + `web/src/tools.js` + vitest testleri (§5.1)
- [ ] 02:00 L1: burun inceltme, ölçek, doku, 6 temel araç, testler yeşil (**Kontrol‑2**: ara kıyas)
- [ ] L1 içinde: lisansı temiz MediaPipe→FLAME eşlemesi (§3 adım 4) ile NC dosyanın yerini değiştir. Kalite düşmüyorsa NC dosya kaldırılır. Bu işi bir B üyesi de yapabilir
- [ ] 07:00 L2: VGGT, video, hız, 6 ek araç (**NİHAİ KARAR**)
- [ ] `eval/` tamamı: landmark hatası, mm hatası, profilsiz kararlılık (§8 madde 7), kör karşılaştırma sayfası
- [ ] `docs/benchmark.md`: Plan A'nın aşama başına süresi ve tepe VRAM'i (3070)

### A2 (3070 #2): arayüz, raporun C bölümü birebir
- [ ] 15:30 3070 #2'de Plan A ortamını kur (§1.1; proje yolu ASCII olmalı)
- [ ] 16:00–17:30 API sözleşmesine (§5.3) uyan **sahte sunucu** (sabit GLB döner, ilerleme taklit eder) ve web iskeleti (Vite + Three.js)
- [ ] `product/inputs.py` (EXIF yönü, HEIC, PNG adlandırma) ve `product/quality.py` (F2 kontrolleri ve Türkçe uyarı kodları, §3 adım 0–1). Eşikler geliştirme setinde ayarlanır
- [ ] 17:30–18:30 `tools/vertex_picker.html` (§5.1; ≤ 45 dk), sonra anatomik noktaları ve `nostril` bölgesini işaretle (A2 veya bir B üyesi, 30 dk) → `assets/template/anchors.json`
- [ ] Yükleme ekranı: 3 zorunlu alan (ön, sağ 45°, sol 45°) + **örnek poz çizimleri** + isteğe bağlı ±90° ve video alanları (F1)
- [ ] F2 mesajları teknik olmayan Türkçe ile ("Yüz bulunamadı, yüzünüz kadrajın ortasında olsun")
- [ ] Kronometre ve adım adım ilerleme (F18)
- [ ] Three.js: OrbitControls (F5), 6 sabit görünüm düğmesi (F10), araç seçilince kamera geçişi (F7)
- [ ] 12 kaydırıcı, `assets/tools.json`'dan otomatik üretilir (birim ve aralık rapordaki tablonun aynısı); anlık mm/° değeri (F6, F14)
- [ ] Yan yana (F8) + perde (F9), "Öncesi" ve "Sonrası" etiketleri her zaman görünür
- [ ] Geri al / sıfırla (F11), dışa aktarma düğmeleri (F12)
- [ ] Ölçüm çizgileri (F15), mm fark haritası + renk çubuğu (F16), 6 görünüm pafta PNG/PDF (F17)
- [ ] Mobil uyum (F19); boş ve hata durumlarında anlamlı metin; büyük, net kontroller
- [ ] Arayüz 21:00'e kadar **sahte bir FLAME GLB ile** geliştirilir; gerçek çıktı gelince takılır
- [ ] Ön yüz kütüphaneleri (Three.js, jsPDF) **yerel paketlenir** (npm build veya `web/vendor/`); CDN yok. Test günü internet olmasa da çalışmalı
- [ ] `scripts/run_test_person.ps1`: tek komutla girdi klasörü → `kisiN_before.glb` + `kisiN_changes.json`

---

## 7. Zaman çizelgesi (Plan A)

| Saat | İş | Kontrol |
|---|---|---|
| 15:30–17:30 | Ortam (iki 3070), FLAME indirme, MediaPipe, BiSeNet, VGGT indirme; 16:30 takım çekimi (§9) | |
| 17:30 | | **Git/Kalma‑1** |
| 17:30–21:00 | L0 | |
| 21:00 | | **Kontrol‑1:** iki çekirdek de sözleşme formatında mesh veriyor mu; ürün katmanı v0 repoda |
| 21:00–02:00 | L1 | |
| 02:00 | | **Kontrol‑2:** ara kıyas (§8) |
| 02:00–07:00 | L2 | |
| 07:00 | | **NİHAİ KARAR** (§8) |
| 07:00–10:30 | Cila, README, lisans tablosu, sunum, yedek demo videosu | |
| 10:30–11:30 | **Tam prova:** geliştirme seti gizli setmiş gibi; OBS + saniyeli saat; üç makine paralel; Plan A **internet kapalı**, Plan B salon interneti ve telefon paylaşımıyla (§7.1) | |
| 12:00 | Sürüm etiketi; **12:30 kod dondurma** (`v1.0-freeze`) | |
| 12:30–13:00 | **A kazanırsa:** Kişi 1 → 3070 #1, Kişi 2 → 3070 #2 (A); Kişi 3 → Colab A100 (B, yedeği Kaggle T4). **B kazanırsa:** Kişi 1 → Colab A100 (B); Kişi 2 ve 3 → iki 3070 (A) | Her makine için bir laptopta saatli ekran kaydı (Plan B'ninki tarayıcıdan) |

### 7.1 Test günü kontrol listesi (Plan C'den, iki planda ortak)
**Provada (10:30):**
- Windows görev çubuğu saati **saniyeli**, uygulama kronometresi açık; OBS tam ekran kaydında ikisi de görünüyor.
- Sunucu önceden başlatılıp ısıtılmış (modeller GPU'da; ilk istek yavaş değil).
- Wi‑Fi kapalıyken uçtan uca çalışıyor (yerel kütüphaneler, yerel ağırlıklar).
- **Plan B kullanılacaksa:** Colab'da işçi ısıtılmış, tünel adresi test laptopunda açık; salon interneti ve telefon paylaşımıyla ayrı ayrı denendi; işlem birimi ≥ 30 (Plan B §3.7, §9).
- `scripts/run_test_person.ps1` tek komutla çalışıyor; süre `docs/benchmark.md`'ye yazıldı.

**12:30:** `git tag v1.0-freeze` ve `git push --tags`. Bundan sonra kod değişmez.

**12:30–13:00 üretim sırası:**
1. Ekran kaydını başlat (saat görünür).
2. Kişi 1'i yükle, model çıkınca GLB + JSON dışa aktar. Kişi 2 ve 3 diğer laptoplarda paralel.
3. Dosya adları tutarlı: `kisi1_before.glb`, `kisi1_changes.json` …
4. Kaydı durdur ve kaydet.

**Yükleme (hackathon.prosicht.com):**
- 6 karakterli takım koduyla giriş; dosya türü seçilerek yüklenir.
- Dosya başına en fazla 2 GB, takım başına toplam 6 GB.
- Panel sunumdan önce kapanır ve kapandıktan sonra dosya eklenemez. **Son 10 dakikaya bırakılmaz.**
- Yüklenecekler: ekran kaydı, sunum, proje raporu, modeller + JSON, repo linki, README.

**Acil durumlar:**

| Sorun | Hamle |
|---|---|
| Kişi 1 > 10 dk'ya yaklaşıyor | Bir alt seviyeye düş (daha az görüş, VGGT'siz) |
| GPU belleği yetmiyor | Görüntü sayısını azalt, bf16 |
| Video kareleri sorun çıkarıyor | Videoyu kapat, yalnız fotoğraflarla çık |
| Doku bozuk | Basit ağırlıklı ortalama dokuya düş (L0) |
| Bir laptop çöktü | Sıcak yedek çekirdek diğer laptopta |

---

## 8. Karşılaştırma ve karar protokolü (iki planda aynı)

**Girdiler:** Geliştirme setindeki **tüm** gönüllüler + 4 takım üyesi. İki çekirdek aynı fotoğraflarla çalıştırılır (Plan A 3070'te, Plan B Colab A100'de; B'nin süresi tünel dahil laptoptan ölçülür); ürün katmanı ortak olduğu için fark yalnız çekirdekten gelir. Puanlar eşit veya fark ≤ 3 ise yerel ve internetsiz olduğu için Plan A seçilir. Plan B'yi, B ekibinin 00:00'daki iç kararıyla seçilen aday (B‑P veya B‑V) temsil eder.

| # | Ölçüm | Nasıl |
|---|---|---|
| 1 | **Süre** | Yüklemeden düzenlenebilir modele (ekran kronometresi) |
| 2 | **Sağlamlık** | Kaç kişide hatasız çıktı verdi (çökme = elenme riski) |
| 3 | **Burun siluet IoU** | ±45° ve ±90° görüşlerde render edilmiş burun maskesi ile fotoğraftaki burun maskesi |
| 4 | **Landmark hatası** | Piksel cinsinden, tüm görüşlerde |
| 5 | **mm hatası** | Kumpasla ölçülen kanat tabanı genişliği ve burun uzunluğu ile modeldeki ölçü |
| 6 | **Kör jüri simülasyonu** | Fotoğraf ile iki çekirdeğin render'ı aynı açılardan, **rastgele sırayla ve isimsiz**. Her takım üyesi A1–A5'i 0–4 puanlar |
| 7 | **Profilsiz kararlılık** (yardımcı) | Aynı kişi iki kez üretilir: tüm görüntülerle ve yalnız ön + ±45° ile. Burun bölgesinde iki mesh arası mesafe (Procrustes sonrası) ve profil eğrisi farkı. Gizli testte ±90° olmayabileceği için önemli |

**Karar formülü (07:00).** Her madde 0–4 puanlanıyor ve 8 puan değerinde, yani madde puanı × 2:

```
Beklenen puan = 2 × (A1 + A2 + A3 + A4 + A5 kör puan ortalamaları)   # en fazla 40
              + hız bonusu (<1 dk: 20, <3 dk: 10, <5 dk: 5)
```

- Toplamı yüksek olan çekirdek **Kişi 1** için kullanılır.
- Geliştirme setinde bir kez bile çökmüş çekirdek, çökme giderilip tekrar test edilmeden Kişi 1'e verilmez.
- Örnek: B, A'dan 3 benzerlik puanı iyi ama 2,5 dk sürüyorsa (+10) ve A <1 dk ise (+20), **A seçilir**.

**Kaybeden çekirdeğin rolü:** Kişi 2/3 üretimi (+5 / kişi), Kişi 1 için sıcak yedek.

**Hibrit (zaman kalırsa, 02:00 ara kıyasında karar verilir):**
- **(a)** Pixel3DMM'in normal/UV tahminleri Plan A optimizasyonuna ek kayıp olarak verilir. Ağlar Colab'da çalıştığı için bu hibrit de Colab'da çalışır.
- **(b)** Plan A'nın tam kafası + VGGTFace'in yüzü (Plan B §4.3). Ancak 02:00'de **hem A hem B‑V** çalışıyorsa denenir. Colab'da çalışır; A'nın kodu Colab'ın kendi Python'una kurulur. `"core": "H"` olarak işaretlenir ve 07:00'de üçüncü aday olarak aynı ölçümlere girer. Tahmini tavan en yüksek seçenek budur, ama < 1 dk'yı koruyup korumadığı ölçülmeli.

---

## 9. Veri (herkes, 16:30 civarı)

- **Eğitim veri seti gerekmez:** Plan A hiçbir ağı eğitmez. FLAME ve hazır ağlar (MediaPipe, BiSeNet, VGGT) her kişi için yalnız oturtmada kullanılır. Veri yalnız doğrulama, parametre ayarı ve 07:00 kararı için gerekir.
- **Geliştirme seti** (açılışta verilir): Plan A laptoplarda işler. Plan B'nin ölçümleri için Drive'daki ve Kaggle'daki özel klasörlere de yüklenir (takım kararı, Plan B §10). Repoya girmez, etkinlik sonunda her yerden silinir.
- **Kamuya açık veri setleri** (H3DS, NeRSemble, REALY, NoW, FaceScape): hepsi kayıt veya başvuru istiyor, onay genelde 1 gün veya daha uzun. Plana konmaz.
- **Takım çekimi** (raporun §4.1 protokolü): 4 kişi × (ön, sağ 45°, sol 45°, sağ 90°, sol 90°, 5–10 sn baş çevirme videosu). İyi ve eşit ışık, nötr ifade, alın açık, gözlüksüz.
  - **Kötü örnekler:** bulanık, karanlık, gözlüklü, yanlış poz, sağ ve sol yer değiştirilmiş (F2 testleri için).
  - **Kumpas veya cetvel ölçümü:** kanat tabanı genişliği, burun uzunluğu (nazion–uç), burun ucu çıkıklığı (yaklaşık) → `olcum.json`.
- **Sağ/sol tanımı:** Rapor "Sağ çapraz: baş sağa yaklaşık 45° dönük" diyor; kimin sağı olduğu yazmıyor. Tek tanım `docs/decisions.md`'ye yazılır (Plan B ile ortak) ve geliştirme setinde bir kişinin fotoğraflarına bakılarak doğrulanır. F2 kontrolü yaw açısının **işaretine** de bakar; sağ ve sol yer değiştirmişse kullanıcıyı uyarır.
- Klasör yapısı: `data/<kisi_id>/{on,sag45,sol45,sag90,sol90}.jpg`, `video.mp4`, `olcum.json`

---

## 10. Riskler ve önlemler

| Risk | Önlem |
|---|---|
| Burun yeterince kişiye özgü çıkmaz | L1'de siluet ve profil kısıtı; L2'de VGGT; gerekirse hibrit (Plan B'nin tahminleri) |
| VGGT 8 GB'a sığmaz | bf16, ≤ 12 görüntü, kafa kırpma; olmazsa L2 VGGT'siz (video yine dokuda kullanılır → +5 korunur) |
| Doku dikişleri | Çok bantlı harmanlama + renk eşitleme; L0'da basit ortalama yedek |
| Bir adım çöker | Her adım zaman aşımlı ve bir alt seviyeye düşer; "model hiç çıkmadı" senaryosu olmaz |
| İki 3070 ortamı farklılaşır | Tek `requirements.txt`; A2 her ana birleştirmeden sonra uçtan uca test eder |
| Araç kenarında basamak veya mm testi tutmuyor | Smoothstep bandı genişletilir; ölçüm noktası çekirdek bölgeye alınır. Testi kırmızı olan araç arayüze girmez |
| Test günü internet yok | Ön yüz kütüphaneleri ve ağırlıklar yerelde; provada Wi‑Fi kapalı denenir |
| Test günü Plan B'nin bulutu çöker (A100 yok, oturum koptu, internet kesik) | Plan A sıcak yedek: Kişi 1–3 iki 3070'te üretilir (Kişi 3, Kişi 1 bittikten sonra 3070 #1'de) |
| Sağ ve sol karışır | `docs/decisions.md`'de tek tanım; F2 yaw işaretini kontrol eder |
| Bir seviye bozulur, geri dönülemez | Her kapıda `git tag`; son çalışan etikete dönülür |

---

## 11. Rapora uygunluk kontrol listesi

| Rapor maddesi | Nerede | Sorumlu |
|---|---|---|
| F1 3 etiketli yükleme alanı + örnek poz çizimi | Arayüz | A2 |
| F2 anlaşılır uyarı | MediaPipe + kalite kontrol + arayüz | A1 / A2 |
| F3 kişiye özgü kafa, **ortalama burun değil** | Burun inceltme (adım 5) | A1 |
| F4 fotoğraftan doku | `product/texture_bake.py` | A1 |
| F5 döndürme ve yakınlaştırma | Three.js | A2 |
| F6 6 temel araç, mm/° | `assets/tools.json` + `web/src/tools.js` + mm/derece testleri (§5.1) | A1 / A2 |
| F7 araca göre kamera | Arayüz | A2 |
| F8 yan yana, F9 perde | Arayüz | A2 |
| F10 6 standart görünüm + otomatik hizalama | FLAME kanonik eksenleri + arayüz | A1 / A2 |
| F11 geri al / sıfırla | Arayüz | A2 |
| F12 GLB + değişiklik JSON'u | `product/export_glb.py` + `GLTFExporter` + JSON şeması (§5.1) | A1 / A2 |
| F13 video (+5) | L2 | A1 |
| F14 6 ek araç | `assets/tools.json`'a ekleme + testleri | A1 |
| F15–F19 | Arayüz | A2 |
| Hız < 1 dk (+20) | Sıcak başlangıç + çekirdek hızı | A1 |
| Lisans tablosu + NC işaretleri, donanım beyanı, KVKK, sınırlar | README + sunum | Ortak (07:00 sonrası) |
| Saatli ekran kaydı | OBS + Windows saniyeli saat + uygulama kronometresi | Herkes, 10:30 provası |
| Kırmızı çizgiler: Kişi 1 ≤ 10 dk, gri mesh yok, ücretli API yok | Zaman aşımlı ve yedekli hat; doku zorunlu; yalnız açık modeller | Herkes |

---

## 12. Hemen şimdi

1. **A1:** FLAME hesabını aç, dosyaları indir ve Plan B ile paylaş: FLAME 2023 Open + `FLAME_masks.pkl` (A ve B‑V), FLAME 2023 + FLAME 2020 (B‑P). B'ye giden dosyalar Drive'daki özel klasöre konur.
2. **A2:** 3070 #2'de ortam kurulumu, sonra Three.js iskeleti + yükleme ekranı; 17:30'dan sonra vertex seçme aracı.
3. **16:30:** 20 dakikalık takım çekimi ve kumpas ölçümü (Plan B ekibiyle birlikte).
4. **Claude + A1:** repo iskeleti + `PROJECT_CONTEXT.md` + `docs/decisions.md`, ortam kurulumu ve L0 kodlaması (emrinizle başlanır).

### 12.1 Koda başlamadan önce hazır olması gerekenler

| # | Ne | Kim | Durum |
|---|---|---|---|
| 1 | Python 3.11, Node 24, git, sürücü (bu bilgisayar) | — | ✅ 5 Aralık'ta kontrol edildi |
| 2 | FLAME hesabı ve indirmeler | Kullanıcı (kayıt kişisel, Claude yapamaz) | ⏳ |
| 3 | GitHub reposu (özel; jüriye erişim teslimde verilir) ve 4 kişinin erişimi | Kullanıcı | ⏳ |
| 4 | A2'nin 3070'inde Python 3.11, Node, git ve ASCII proje yolu | A2 | ⏳ |
| 5 | Takım fotoğrafları ve rıza (16:30 çekimi) | Herkes | ⏳ |
| 6 | Geliştirme seti (açılışta verilir): laptoplara ve Plan B için Drive/Kaggle özel klasörüne | Herkes | ⏳ |
| 7 | Ağırlık paylaşımı: A1 ↔ A2 USB veya takım diski, Plan B'ye Google Drive özel klasör | Herkes | ⏳ |

2 ve 3 olmadan da başlanabilir: repo iskeleti, `inputs.py`, `quality.py`, rasterleştirici ve web iskeleti FLAME'siz yazılır. FLAME dosyaları gelince 17:30 kapısına geçilir.
