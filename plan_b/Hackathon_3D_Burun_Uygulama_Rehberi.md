# 3D Burun Simülasyonu — Uçtan Uca Uygulama Rehberi (AI ile Adım Adım)

> **Konu:** Marmara Bölgesi Yapay Zekâ Hackathonu / Pro Sicht — Fotoğraftan 3D Burun Simülasyonu
> **Donanım:** Colab A100 · Kaggle T4 · Laptop RTX 5050 (8 GB)
> **Bu rehberin dürüstlük notu:** Buradaki komutların bir kısmı repo README'lerinden alındı, bir kısmı genel bilgidir. Her adımın sonunda **[DOĞRULA]** ve **Kabul kriteri** var. Kabul kriteri geçmeden sonraki adıma geçme. Hiçbir şey bu rehberi yazan tarafından çalıştırılıp test edilmedi.

---

## 0. Bu rehber nasıl kullanılır

Her aşama aynı kalıpta ilerler:

1. **Amaç** — ne yapıyoruz, hangi puanı etkiliyor.
2. **AI'ya verilecek görev (prompt)** — kopyala, kodlama asistanına ver.
3. **Kabul kriteri** — bitti sayılması için ölçülebilir şart.
4. **Doğrula / Yedek plan** — olmazsa ne yapılır.

**AI ile çalışma kuralları (zaman kazandırır):**

- Her oturumun başında AI'ya `PROJECT_CONTEXT.md` dosyasını ver (Bölüm 4'te şablon var). AI'nın bağlamı kaybetmesini önler.
- AI'dan **tek seferde tüm projeyi isteme.** Tek aşama, tek dosya seti, tek test iste.
- Her görevde AI'ya şunu söyle: *"Önce planını yaz, sonra kodla. Kodun yanında çalıştırma komutunu ve bir doğrulama testini ver."*
- AI'nın ürettiği her şeyi çalıştır. "Çalışmalı" diye kabul etme.
- Her kapı (Gate) geçildiğinde `git tag` at. Bozulursa geri dönersin.
- Kodlama asistanları rehberde serbest. Ücretli/kapalı 3D üretim API'leri **yasak**.

---

## 1. Hedef, puan haritası, kırmızı çizgiler

### 1.1 Puan haritası (135)

| Kategori | Puan | Nerede kazanılır |
|---|---|---|
| A. Benzerlik ve gerçekçilik | 40 | Geometri + doku + burun kişiye özgülüğü (Bölüm 7–9, 14) |
| B. Burun araçları | 30 (24 temel + 6 ek) | Bölüm 11 |
| C. Karşılaştırma ve arayüz | 20 | Bölüm 11–12 |
| D. Sunum ve teknik derinlik | 10 | Bölüm 16 |
| Bonus: hız / video / kişi 2–3 | +35 | Bölüm 10, 12, 15 |

### 1.2 Kırmızı çizgiler (kaçınılacak durumlar)

- Kişi 1 modeli **10 dakikada çıkmazsa** puan yok. Önce yavaş ama kararlı çalışan akış, sonra hızlandırma.
- Dokusuz (gri) mesh veya 2D rötüş: **A = 0**.
- Ücretli/kapalı 3D API: yasak.
- Ekran kaydında saat görünmüyorsa hız bonusu doğrulanamaz.
- 12:30 kod dondurma. 13:00'te panel kapanır, sonra dosya eklenemez.

### 1.3 Yapmayacaklarımız (bilinçli kapsam dışı)

- Sıfırdan büyük model eğitmek.
- 2D difüzyonla "sonuç resmi" üretmek (önceki LandmarkDiff önerisi bu yarışmada **geçersiz**).
- Skullptor (eğitilmiş modeli yayımlanmıyor, DAViD yedeği düşük kalite).
- Native mobil uygulama.

---

## 2. Mimari ve karar özeti

```
[Tarayıcı: Ön Yüz]  ──fotoğraf/video──▶  [Arka Uç: Python/FastAPI + GPU]
  Three.js                                  1) Kalite kontrol (MediaPipe)
  - 3D görüntüleme                          2) Kare seçimi (video)
  - Kaydırıcılar (düzenleme tarayıcıda)     3) VGGT + Pixel3DMM + VGGTFace → FLAME topolojili ağ
  - Öncesi/sonrası, 6 görünüm               4) Kanonik poz + ölçek
  - GLB/JSON dışa aktarma                   5) Doku pişirme (UV)
        ◀── model.glb + regions.json ───    6) (Sonra) Burun rafinesi
```

**Temel kararlar:**

| Karar | Seçim | Gerekçe |
|---|---|---|
| Geometri | VGGT → Pixel3DMM UV → VGGTFace (TopBA) | Sabit topolojili ağ üretir; burun bölgesi bir kez tanımlanır |
| Şablon | FLAME 2023 **Open** | CC-BY-4.0, ticari kullanıma açık. Diğer FLAME sürümleri ticari olmayan |
| Düzenleme | **Tarayıcıda**, vertex dizileri üzerinde | Sunucu gidiş gelişi yok, kaydırıcı anlık |
| Yedek geometri | Pixel3DMM çoklu görüntü FLAME fitting | VGGTFace takılırsa |
| Dokunun kaynağı | Kişinin kendi fotoğrafları (izdüşüm) | Kural: doku kişinin kendi fotoğrafından gelmeli. Üretken doku **kullanma** |

---

## 3. Takım ve donanım rolleri

| Donanım | Rol | Not |
|---|---|---|
| **Colab A100** | Geometri hattı kurulumu, deneyler, rafine | Pixel3DMM resmi kurulumu A100 mimarisini kapsıyor |
| **Kaggle T4** | Paralel iş: dev setini toplu işleme, deney | T4'te bf16 yok, fp16 kullan. Sunucu olarak kullanışsız |
| **Laptop RTX 5050** | Ön yüz geliştirme, yerel test | Blackwell (sm_120): PyTorch ≥ 2.7 + **CUDA 12.8+** (cu128) gerekir |

**Canlı test üretimi hangi makinede?** Bölüm 6.4'teki kıyaslama sonucuna göre karar ver (en geç Kapı 2'de). Colab'da oturum kopması ve tünel kırılganlığı riski var; laptop çalışıyorsa test için en güvenlisi odur.

**Takım böleniyorsa (öneri):**
- Kişi A: Arka uç geometri + doku (Bölüm 6–9).
- Kişi B: Ön yüz + araçlar (Bölüm 11–12).
- Kişi C: Doğrulama, test, README, sunum (Bölüm 13, 16) + deneyler (Bölüm 14).
- Tek kişiysen sırayı koru: arka uç → ön yüz → doğrulama.

---

## 4. Repo yapısı ve bağlam dosyası

### 4.1 Önerilen yapı

```
nose3d/
├─ PROJECT_CONTEXT.md        # AI'ya her oturumda verilecek
├─ README.md                 # teslim için (Bölüm 16)
├─ LICENSES.md               # model/kütüphane lisans tablosu
├─ backend/
│  ├─ app.py                 # FastAPI
│  ├─ pipeline/
│  │  ├─ quality.py          # F2: kalite/poz kontrolü
│  │  ├─ frames.py           # video kare seçimi (F13)
│  │  ├─ geometry.py         # VGGT + Pixel3DMM + VGGTFace sarmalayıcı
│  │  ├─ canonical.py        # hizalama + ölçek
│  │  ├─ texture.py          # UV doku pişirme
│  │  └─ export.py           # GLB + regions.json yazımı
│  ├─ third_party/           # VGGTFace, pixel3dmm (git submodule/klon)
│  └─ tests/
├─ data/
│  ├─ dev/                   # geliştirme seti (paylaşılmaz, git'e koyma!)
│  ├─ template/              # FLAME şablonu, UV, anchors.json, regions
│  └─ tools.json             # burun araçları tanımı
├─ frontend/
│  ├─ index.html, src/       # Three.js uygulaması
│  └─ tests/
├─ scripts/
│  ├─ setup_colab.sh, setup_kaggle.sh, setup_laptop.md
│  ├─ run_test_person.sh     # test günü tek komut
│  └─ vertex_picker.html     # anchor noktası seçme aracı
└─ docs/ decisions.md        # karar günlüğü
```

> **Önemli:** `data/dev/` ve gönüllü fotoğrafları `.gitignore`'a. Rehber, gönüllü verisinin paylaşılmamasını istiyor. Repo herkese açıksa fotoğraf yükleme.

### 4.2 `PROJECT_CONTEXT.md` şablonu (kopyala, doldur)

```markdown
# PROJE BAĞLAMI (AI için)
Görev: 3-5 telefon fotoğrafı (+ opsiyonel video) → kişiye özgü, DOKULU 3D kafa (GLB) → burun düzenleme kaydırıcıları (mm/derece) → öncesi/sonrası karşılaştırma.
Yasak: 2D rötüş, dokusuz mesh, ücretli/kapalı 3D API. Açık kaynak model serbest.
Hız hedefi: Kişi 1 yüklemeden düzenlenebilir modele < 60 sn (zorunlu üst sınır 10 dk).
Teknik hat: VGGT (kamera+nokta haritası) + Pixel3DMM (UV) + VGGTFace (TopBA) → FLAME topolojili ağ → UV doku pişirme → GLB.
Düzenleme: tarayıcıda (Three.js), vertex dizileri üzerinde; araç tanımları data/tools.json'da.
Birimler: model koordinatları METRE. Slider mm → /1000.
Konvansiyonlar: eksenler x=sağ, y=yukarı, z=ileri (baş kanonik pozda). Kamera: VGGT OpenCV konvansiyonu → render öncesi dönüştür.
Donanım: Colab A100 (sm_80), Kaggle T4 (sm_75, bf16 yok), Laptop RTX 5050 (sm_120, cu128 gerekli).
Çalışma kuralı: Önce plan, sonra kod. Her modülle birlikte test ve çalıştırma komutu ver. Bilmediğin API'yi uydurma; repodan oku.
Mevcut durum: (her aşamada güncelle)
```

---

## 5. Aşama 0 — Zemin (ilk 30–60 dk)

### 5.1 Yapılacaklar

1. **GitHub/GitLab repo** oluştur (özel olabilir; jüriye erişim ver).
2. **FLAME hesabı:** `flame.is.tue.mpg.de` kayıt ol, lisansı kabul et. **FLAME 2023 Open** modelini indir (CC-BY-4.0). Pixel3DMM kendi kurulumunda FLAME2020 ve FLAME2023 ister (ticari olmayan sürümler) — bunu `LICENSES.md`'de işaretle.
3. **VGGT ağırlıkları:**
   - Orijinal `facebook/VGGT-1B` ağırlıkları **ticari olmayan** (CC-BY-NC-4.0).
   - `facebook/VGGT-1B-Commercial` için Hugging Face'te **başvuru formu** doldur (otomatik onay iddiası var, **doğrula**).
   - Başvuru onaylanana kadar orijinali kullan, README'de "ticari değil" diye işaretle.
4. **Geliştirme setini** (gönüllü fotoğraf/video) `data/dev/<kişi_id>/` altına koy. Dosya adı kuralı: `front.jpg, r45.jpg, l45.jpg, r90.jpg, l90.jpg, video.mp4`.
5. `LICENSES.md` iskeletini oluştur (Bölüm 16.2).

### 5.2 Karar: sağ/sol tanımı

Rehber "sağ çapraz: baş sağa ~45° dönük" diyor. Yani **fotoğrafı çekilen kişinin başı sağa dönük**. Bunu `docs/decisions.md`'ye yaz ve tüm kodda tek bir sözleşme kullan. Dev setinde bir kişinin fotoğraflarına bakıp doğrula.

**Kabul kriteri:** Repo hazır, FLAME 2023 Open indirildi, VGGT erişimi var, dev seti klasörde.

---

## 6. Aşama 1 — Ortam kurulumu (Kapı 1'in ilk yarısı)

> Bu en riskli aşama. Kurulum zinciri uzun. **İlk iş bu.**

### 6.1 Colab A100 (öncelikli)

**Bilinen gereksinimler (Pixel3DMM resmi README):**
Python 3.9, `torch ... --index-url https://download.pytorch.org/whl/cu118`, `TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6+PTX"`, sonra:
```bash
pip install git+https://github.com/facebookresearch/pytorch3d.git@stable
pip install git+https://github.com/NVlabs/nvdiffrast.git
pip install -r requirements.txt
pip install -e .
```
**VGGTFace (README):** önce Pixel3DMM kur (yalnızca UV tahmin ağırlıklarını indir; `download_flame2023.sh` gerekmiyor), VGGT ağırlığını `./pretrained_weights/vggt_weights.pt` olarak yerleştir, maskeler için `pyfacer` kur. Bilinen sorun: `forward() got an unexpected keyword argument 'bbox_scale_factor'` hatasında `preprocess.py` içinden `bbox_scale_factor=1.25` argümanını sil.

**AI'ya verilecek görev:**
```
Bağlam: PROJECT_CONTEXT.md ekte.
Görev: Colab A100 için scripts/setup_colab.sh yaz.
Hedef: Aynı ortamda hem Pixel3DMM hem VGGT hem VGGTFace çalışsın.
Bilinen gereksinimler: Pixel3DMM resmi README Python 3.9 + torch cu118 + TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6+PTX" ister;
VGGTFace README'si Pixel3DMM kurulumunu, pretrained_weights/vggt_weights.pt'yi ve pyfacer'ı ister.
Yapman gerekenler:
1) İlgili repoları klonla ve README'lerini OKU; komutları uydurma.
2) Colab'ın varsayılan Python sürümü ile uyumsuzluk varsa çözüm öner (örn. conda ortamı) ve nedenini yaz.
3) Kurulumdan sonra çalıştırılacak bir smoke test yaz: import'lar, CUDA görünürlüğü, VGGT'nin 3 örnek görüntüyle forward çalıştırılması.
4) Ortamı Drive'a paketleme (conda-pack veya wheel cache) için komutları ekle ki oturum kapanınca baştan kurulmasın.
Çıktı: script + smoke test + sürüm tablosu.
```
**[DOĞRULA]:** Colab'da Python 3.9 kurulumu (ör. condacolab) sorunsuz mu? Denemeden "çalışır" deme. Pixel3DMM varsayılan Colab Python'unda da çalışabilir; önce onu dene, import hatası alırsan conda'ya geç.

**Kabul kriteri:** Smoke test yeşil. `nvidia-smi` A100 gösteriyor. VGGT 3 görüntüyle çalıştı.

### 6.2 Kaggle T4

Aynı script, **fp16** (T4'te bf16 yok). VGGT README'sinde bf16 için Ampere ve üstü deniyor; daha eskide fp16'ya düşülüyor. Kaggle'da internet açık olmalı.
**Kabul kriteri:** Aynı smoke test T4'te geçti.

### 6.3 Laptop RTX 5050 (cu128)

**Gerçek bulgu:** PyTorch ≥ 2.7 ve CUDA ≥ 12.8 ile derlenmiş sürümler sm_120'yi destekliyor. Ama Pixel3DMM'in resmi arch listesi (7.5/8.0/8.6) ve cu118'i sm_120'yi içermiyor.

**AI'ya verilecek görev:**
```
Görev: Windows/Linux laptop (RTX 5050 Laptop, 8 GB, sm_120) için setup_laptop.md yaz.
Kısıt: PyTorch cu128 (>=2.7). PyTorch3D ve nvdiffrast'ı kaynaktan TORCH_CUDA_ARCH_LIST="12.0" ile derle.
Adımlar: CUDA Toolkit 12.8, derleyici (Windows'ta MSVC), venv/conda, PyTorch cu128, PyTorch3D, nvdiffrast, Pixel3DMM requirements, VGGT.
Her adımda başarısızlığı yakalayacak kontrol komutu yaz (örn. torch.cuda.get_arch_list() içinde sm_120 var mı).
Derleme başarısız olursa hangi kütüphane yüzünden olduğunu raporla; tahmin yürütme.
```
**Zaman sınırı:** Bu adıma **en fazla 2 saat** ver. Olmazsa laptopu yalnızca ön yüz/test için kullan, arka ucu Colab'da çalıştır (ve bunu karar günlüğüne yaz).

### 6.4 Kıyaslama (Kapı 2'den önce yap)

Aynı dev kişisi için `geometry.py`'yi her donanımda çalıştırıp süre ve tepe VRAM'i `docs/benchmark.md`'ye yaz:

| Donanım | Model yükleme | VGGT | Pixel3DMM UV | TopBA | Toplam | Tepe VRAM |
|---|---|---|---|---|---|---|
| A100 | | | | | | |
| T4 | | | | | | |
| 5050 | | | | | | |

Referans: VGGTFace makalesi 16 görüntü için RTX 4090'da 10 sn'den kısa süre bildiriyor. Diğer kartlar için ölçüm yok, kendin ölçeceksin. VGGT bellek ölçümleri kaynaklar arasında tutarsız, **8 GB'a sığacağını varsayma, ölç.**

---

## 7. Aşama 2 — Geometri hattı (Kapı 1)

### 7.1 Amaç
3–5 fotoğraf (+ video karelerinden) → FLAME topolojili, kişiye özgü yüz ağı.

### 7.2 Önce elle çalıştır, sonra sarmala

1. VGGTFace'in README'deki örnek komutlarıyla **bir dev kişisinde** çalıştır. Çıktı dosyalarının formatını ve topolojisini not et.
2. **Ağın topolojisi FLAME mi?** Vertex sayısı FLAME şablonuyla aynı mı? UV koordinatı var mı? FLAME şablon dosyasına (UV'li `head_template.obj` veya muadili) ihtiyaç var mı? **Bu soruların cevabını README ve kodundan öğren, tahmin yürütme.**
3. Çıktıyı Python'dan çağrılabilir bir fonksiyona çevir.

**AI'ya verilecek görev:**
```
Görev: backend/pipeline/geometry.py yaz.
Arayüz: reconstruct_geometry(image_paths: list[str]) -> dict
  dönüş: {"vertices": (V,3) float32 [metre], "faces": (F,3) int32, "uv": (V,2) veya (Vt,2),
          "cameras": [{"K": 3x3, "R": 3x3, "t": 3, "image": path}], "timings": {...}}
Önce third_party/vggtface içindeki kodu ve README'yi OKU. Orada olmayan fonksiyon çağırma.
Modelleri bir kez yükleyen bir sınıf yap (singleton); her istekte yeniden yükleme yok.
Zaman ölçümlerini aşama başına kaydet.
Test: data/dev/<kişi>/ üzerinde çalıştır, ağı .ply olarak yaz, vertex/face sayısını yazdır.
```

### 7.3 Doğrulama
- Ağı MeshLab/Blender veya basit bir Three.js sayfasıyla gözle kontrol et. Burun yassı mı, kulaklar var mı, delik/kırık var mı?
- **Alttan bak:** burun delikleri var mı? FLAME burun deliklerini yeterli ayrıntıda tutuyor mu? **[DOĞRULA — bilinmiyor]** Çıkan sonuca göre Bölüm 14'teki burun alt bölümleme (subdivision) önceliğini belirle.

### 7.4 Yedek (Kapı 1 saat sınırı: **~4. saat**)
VGGTFace çalışmazsa Pixel3DMM'in **çoklu görüntü** FLAME fitting moduna geç (README'de `Multi-Image Inference` var; hız/doğruluk ayarı mevcut). Bu da çalışmazsa tek görüntü fitting ile ön fotoğraftan başla (kalite düşer ama pipeline ilerler).

**Kabul kriteri (Kapı 1):** Dev kişisi için fotoğraflardan FLAME-topolojili ağ üretildi, gözle makul, süre ölçüldü.

---

## 8. Aşama 3 — Kanonik poz, ölçek ve burun bölgesi

### 8.1 Kanonik poz (otomatik hizalama)
Rehber: model yüz noktalarına göre baş dik ve düz karşıya baksın.
- Şablon ağın bir kez seçilen **anchor noktaları** (göz köşeleri, burun ucu, çene) üzerinden Procrustes (benzerlik dönüşümü) ile ağı kanonik koordinata taşı: **x=sağ, y=yukarı, z=ileri**, merkez = burun kökü yakını.
- Kameraları aynı dönüşümle taşı (doku pişirme için gerekli).

### 8.2 Ölçek ve birim (mm tutarlılığı)
- VGGT ölçeği keyfi. Fotoğraftan **mutlak mm bilgisi çıkmaz.** FLAME metrik bir şablon olduğu için ağı FLAME'in ortalama ölçeğine normalize et (ör. iki göz iç köşesi arası mesafe/yüz genişliği için popülasyon ortalaması). **Bunu sunumda açıkça söyle:** "Kaydırıcı mm'si modeldeki birimle tutarlıdır; mutlak ölçek FLAME metrik prior'a dayanır."
- Birimi doğrula: ağ koordinatlarının metre mi milimetre mi olduğunu bir ölçümle kontrol et (iç göz mesafesi ~ 0.03 m civarı olmalı; **[DOĞRULA]**).

### 8.3 Anchor noktaları (vertex picker)
Şablon topolojisi sabit olduğundan indeksleri **bir kez** seçersin. Tablo/indeks listesi uydurma; aracı kullan.

**AI'ya verilecek görev:**
```
Görev: scripts/vertex_picker.html yaz.
Three.js ile template.obj'yi göster; tıklanan vertex'in indeksini ve koordinatını panele yaz;
"Bu noktayı şu isimle kaydet" dropdown'ı ile data/template/anchors.json üret.
İsimler: nasion, rhinion, supratip, pronasale (burun ucu), subnasale, columella_mid,
alare_L, alare_R (kanat dış), alar_base_L, alar_base_R (kanat tabanı), nostril_center_L/R,
endocanthion_L/R (iç göz köşeleri), cheilion_L/R, menton.
Fare ile döndürme ve sol/sağ taraf renkli simetri gösterimi olsun.
```
**Kabul kriteri:** `anchors.json` dolu; simetrik noktalar (L/R) x ekseninde yaklaşık ayna.

### 8.4 Bölge ağırlıkları (bir kez, şablonda)
Her araç için vertex başına ağırlık `w ∈ [0,1]` ve yön. Yöntem:
1. Şablon ağda **geodezik mesafe** (kenar grafı üzerinde Dijkstra) hesapla.
2. Çekirdek bölgeden uzaklığa göre **smoothstep** ile sıfıra indir (kenarda basamak/yırtılma olmasın).
3. Sonuçları `data/template/regions.npz` (veya `regions.json`) olarak kaydet.

FLAME'in resmi vertex maskeleri de indirilebiliyor (burun maskesi bölgeyi sınırlamak için kullanılabilir).

**Kabul kriteri:** Her araç için ağırlık haritası renklendirilerek görüldü, bölge burnu kaplıyor ve kenarlara doğru yumuşakça sönüyor.

---

## 9. Aşama 4 — Doku (Kapı 2)

### 9.1 Amaç
A2 puanı (ten, kaş, göz, dudak fotoğraftaki gibi). Kural: **kişinin kendi fotoğraflarından**; üretken doku yok.

### 9.2 Algoritma (temel sürüm)
Her UV texel için:
1. UV → 3D konum ve normal (ağı UV uzayına rasterize et; PyTorch3D/nvdiffrast ile).
2. Her kamera için: 3D konumu görüntüye izdüşür, **görünürlük** (derinlik testi: kameradan ağı render edip derinlik karşılaştır), **ağırlık = max(0, dot(normal, görüş yönü))** ve görüntü kenarına yakınlığa göre azaltma.
3. Ağırlıklı ortalama. Dikişleri azaltmak için **çok bantlı (Laplacian) harmanlama**.
4. Boş texel'leri komşulardan doldur (padding/inpaint) ve eksik bölgeleri (arka kafa, kulak arkası, boyun) **ten rengi ortalamasıyla** doldur.
5. Parlama/ışık: ilk sürümde dokunma. (Optimizasyon Bölüm 14'te.)

**Kamera uyarısı (sık hata):** VGGT kameraları OpenCV konvansiyonunda (x sağ, y aşağı, z ileri). nvdiffrast/PyTorch3D farklı konvansiyonlar kullanır. İlk testte **tek kamerayla izdüşürülmüş doku, fotoğrafın kendisiyle örtüşüyor mu** kontrol et; yanlış çıkarsa eksen çevirmesini düzelt.

**AI'ya verilecek görev:**
```
Görev: backend/pipeline/texture.py yaz.
Girdi: kanonik ağ (vertices, faces, uv), kameralar (K,R,t), görüntüler, çıktı çözünürlüğü (2048).
Çıktı: texture.png (2048x2048), kapsama maskesi.
Adımlar: UV rasterizasyonu → kamera başına görünürlük (derinlik testi) → normal*bakış ağırlığı →
çok bantlı harmanlama → boşluk doldurma.
Kamera konvansiyonu: VGGT OpenCV (x sağ, y aşağı, z ileri). Render kütüphanesinin konvansiyonuna dönüşümü AÇIKÇA yaz.
Testler: (1) Tek kameranın dokusu o fotoğrafla örtüşüyor mu: debug görüntüsü üret.
(2) Dikiş enerjisi metriği: komşu kamera sınırlarında renk farkı ortalaması.
Dikkat: üretken (difüzyon/GAN) hiçbir şey kullanma; yalnızca fotoğraf piksellerinden doku.
```

### 9.3 Doğrulama
- Doku görselini aç: burun, göz, dudak bölgeleri fotoğraftaki yerinde mi? Kayma/bulanıklık var mı?
- GLB'ye uygula ve Three.js'te çevirerek bak. Bu, A2'nin jüri bakışının provasıdır.

**Kabul kriteri (Kapı 2):** Dokulu GLB tarayıcıda açılıyor, döndürülüyor, kişi tanınıyor (en az 2/4 seviyesi). **Burada laptop/Colab test kararını ver** (Bölüm 6.4).

---

## 10. Aşama 5 — Arka uç API

**AI'ya verilecek görev:**
```
Görev: backend/app.py (FastAPI) yaz.
Uç noktalar:
  POST /api/reconstruct (multipart: front, r45, l45 zorunlu; r90, l90, video opsiyonel) -> {job_id}
  GET  /api/jobs/{id} -> {status, stage, progress, elapsed_s, warnings[]}
  GET  /api/jobs/{id}/model.glb , /regions.json
Davranış: Sunucu başlarken tüm modelleri GPU'ya yükle (warm-up). İş arka planda çalışsın.
Aşama bazlı ilerleme: kalite -> kareler -> geometri -> kanonik -> doku -> dışa aktarma.
Süre ölçümü: kullanıcı yüklemeyi bitirdiği an (upload_done) -> model hazır an. İlerlemede göster (F18).
Hata: teknik olmayan Türkçe uyarılar (kalite.py'den).
CORS açık (ön yüz farklı makinede olabilir). Büyük dosyalar için akış (stream).
```

### 10.1 Kalite/poz kontrolü (F2)
MediaPipe Face Landmarker (Apache 2.0) ile:
- Yüz bulundu mu? Yüz kadraj oranı yeterli mi?
- Yaw tahmini ön ≈ 0°, çapraz ≈ ±45° ile uyuşuyor mu? (Eşikleri **dev setinde kalibre et**, tahmini sayıları körü körüne kullanma.)
- Bulanıklık: yüz kırpığında Laplacian varyansı eşiği.
- Işık: aşırı karanlık/parlak histogram.
Mesajlar teknik olmayan Türkçe: "Fotoğraf biraz bulanık görünüyor, lütfen telefonu sabit tutup tekrar çekin."

### 10.2 Video kare seçimi (F13, +5)
- ffmpeg ile kareleri çıkar (ör. 3–5 fps), her karede MediaPipe ile yaw tahmin et.
- Netlik (Laplacian varyansı) ve yaw çeşitliliğine göre **6–10 kare** seç (toplam girdi ≤ 16 olsun; VGGTFace 16 görünümle raporlanmış).
- Bu kareler geometri hattına **gerçekten** girmeli (kural: video geometrisi model üretiminde aktif kullanılmalı). README'de nasıl kullanıldığını yaz.

### 10.3 Kişi 2 ve 3 için
Aynı hat; **paralel çalıştırma** yerine sıralı çalıştır (GPU çekişmesi). Her biri < 10 dk.

---

## 11. Aşama 6 — Ön yüz, araçlar, karşılaştırma (Kapı 3)

### 11.1 Teknoloji ve kural
Three.js (+ OrbitControls, GLTFLoader, GLTFExporter), Vite veya düz modüller. **Bütün kütüphaneleri yerel paketle** (npm build). Test gününde internet bağımlılığı olmasın.

### 11.2 Araç tanım dosyası `data/tools.json` (kod ile veriyi ayır)

```json
{
  "version": 1,
  "tools": [
    {
      "id": "dorsum_hump", "label_tr": "Burun sırtı kemeri", "level": "temel",
      "unit": "mm", "min": -4, "max": 2, "default": 0,
      "type": "translate", "direction": [0, 0, 1], "symmetric": false,
      "anchors": ["rhinion", "supratip"], "reference_view": "right_profile",
      "measure": {"kind": "point_z", "anchor": "rhinion"}
    },
    {
      "id": "tip_projection", "label_tr": "Burun ucu çıkıklığı", "level": "temel",
      "unit": "mm", "min": -4, "max": 4, "default": 0,
      "type": "translate", "direction": [0, 0, 1], "symmetric": false,
      "anchors": ["pronasale"], "reference_view": "right_profile",
      "measure": {"kind": "point_z", "anchor": "pronasale"}
    },
    {
      "id": "tip_rotation", "label_tr": "Burun ucu kalkıklığı", "level": "temel",
      "unit": "deg", "min": -15, "max": 15, "default": 0,
      "type": "rotate_x", "pivot_anchor": "rhinion", "symmetric": false,
      "anchors": ["pronasale", "subnasale"], "reference_view": "right_profile",
      "measure": {"kind": "angle", "from": "subnasale", "to": "pronasale"}
    },
    {
      "id": "tip_width", "label_tr": "Burun ucu genişliği", "level": "temel",
      "unit": "mm", "min": -3, "max": 1, "default": 0,
      "type": "scale_x_total", "symmetric": true,
      "anchors": ["pronasale"], "reference_view": "front",
      "measure": {"kind": "distance", "a": "tip_L", "b": "tip_R"}
    },
    {
      "id": "alar_base_width", "label_tr": "Kanat tabanı genişliği", "level": "temel",
      "unit": "mm", "min": -4, "max": 2, "default": 0,
      "type": "scale_x_total", "symmetric": true,
      "anchors": ["alar_base_L", "alar_base_R"], "reference_view": "bottom",
      "measure": {"kind": "distance", "a": "alar_base_L", "b": "alar_base_R"}
    },
    {
      "id": "dorsum_width", "label_tr": "Burun sırtı genişliği", "level": "temel",
      "unit": "mm", "min": -2, "max": 2, "default": 0,
      "type": "scale_x_total", "symmetric": true,
      "anchors": ["rhinion"], "reference_view": "front",
      "measure": {"kind": "distance", "a": "dorsum_L", "b": "dorsum_R"}
    }
  ]
}
```
Ek 6 araç (burun kökü, uzunluk, delikler arası köprü, kanat açıklığı, eğrilik düzeltme %, uç üstü çukurluğu) aynı şemayla eklenir, aralıklar rehberdeki gibi.

> Not: `tip_L/tip_R`, `dorsum_L/dorsum_R` gibi ölçüm noktalarını da vertex picker ile anchor olarak ekle.

### 11.3 Deformasyon matematiği (hepsi tarayıcıda)

- `p' = p + Σ_t d_t(p)` — araçlar **toplamsal** ve birbirinden bağımsız.
- **Öteleme:** `d = (değer_mm / 1000) · w(p) · yön`.
- **Toplam genişlik değişimi (simetrik):** her yarı `değer/2`. `d_x = sign(p_x) · (değer_mm/1000)/2 · w(p)`. Böylece "genişlik −3 mm" gerçekten iki nokta arası mesafeyi 3 mm azaltır.
- **Dönme (derece):** bölge ağırlığıyla küçültülmüş açı: `θ(p) = değer_deg · w(p)`; pivot etrafında x ekseninde döndür; `d = R(θ)(p − pivot) + pivot − p`.
- **Yüzde (eğrilik düzeltme):** orta çizgiden sapmayı `değer%` kadar azalt.
- Her ayarda normalleri yeniden hesapla (`computeVertexNormals`). Doku UV'si sabit olduğu için dokuyla birlikte hareket eder.

**AI'ya verilecek görev:**
```
Görev: frontend/src/tools.js yaz (Three.js, vanilla JS).
Girdi: base positions (Float32Array), regions (tool_id -> Float32Array w, V), anchors, tools.json.
Fonksiyon: applyTools(values: {tool_id: number}) -> Float32Array (yeni konumlar).
Tür desteği: translate, scale_x_total (simetrik toplam genişlik), rotate_x (pivot anchor), percent.
Her araç için measure(tool, positions) fonksiyonu yaz (point_z, distance, angle).
Test (vitest): her araç için slider=±X iken measure(sonra)-measure(önce) ≈ X (mm veya derece), tolerans %1.
Performans: 5k vertex için güncelleme < 5 ms; requestAnimationFrame ile.
Kenarlarda basamak olmadığını test et: komşu vertexler arası yer değiştirme farkı eşiğin altında.
```

### 11.4 Ekranlar ve özellikler (F kodlarıyla)

| Kod | Özellik | Uygulama notu |
|---|---|---|
| F1 | 3 etiketli yükleme alanı + örnek poz çizimi | Sürükle-bırak, önizleme küçük resmi |
| F2 | Anlaşılır uyarı | Arka uçtan `warnings[]` |
| F5 | Döndür/yakınlaştır | OrbitControls |
| — | Otomatik hizalama | Ağ zaten kanonik pozda geliyor (Bölüm 8.1) |
| F6 | 6 kaydırıcı + anlık mm/° değeri | `tools.json`'dan otomatik üret |
| F7 | Araç seçilince kamera referans görünüme döner | Yumuşak kamera animasyonu (lerp/slerp) |
| F8 | Öncesi/sonrası yan yana (aynı kamera) | İki sahne, tek kamera, "Öncesi"/"Sonrası" etiketi |
| F9 | Perde (kaydırmalı) | Tek canvas, **scissor test** ile iki mesh'i böl |
| F10 | 6 sabit görünüm tek tık | Ön 0°, sağ çapraz +45°, sağ profil +90°, sol çapraz −45°, sol profil −90°, alt |
| F11 | Sıfırla + Geri al (undo/redo) | Değer yığını |
| F12 | GLB + değişiklik JSON'u | `GLTFExporter` (düzenlenmemiş ve düzenlenmiş), JSON şeması aşağıda |
| F15 | Ölçüm çizgileri | `measure` fonksiyonlarından çizgi ve açı etiketi |
| F16 | mm fark ısı haritası | Vertex başına `‖p' − p‖` → renk skalası |
| F17 | 6 görünüm pafta (PNG/PDF) | 12 offscreen render → tek canvas → indir; PDF için yerel jsPDF |
| F18 | Canlı süre | `performance.now()` + sunucu `elapsed_s` |
| F19 | Mobil uyumlu | CSS grid/flex, dokunmatik kontrol |

**6 görünüm kameraları:** hedef = baş merkezi, sabit uzaklık, yön vektörleri: ön `(0,0,1)`, ±45° `(±sin45, 0, cos45)`, ±90° `(±1,0,0)`, alt `(0,−1,0.2)` gibi. Aynı kamera parametrelerini öncesi ve sonrası için kullan.

### 11.5 Değişiklik JSON şeması (F12)

```json
{
  "version": 1,
  "model": "kisi1_before.glb",
  "units": {"length": "mm", "angle": "deg"},
  "changes": [
    {"tool": "dorsum_hump", "value": -2.0, "unit": "mm"},
    {"tool": "tip_rotation", "value": 5.0, "unit": "deg"}
  ],
  "created_at": "ISO-8601"
}
```

**Kabul kriteri (Kapı 3):** 6 temel araç çalışıyor, mm testleri yeşil, F7–F12 çalışıyor, dev kişisi ile baştan sona akış (yükle → model → düzenle → karşılaştır → dışa aktar) hatasız.

---

## 12. Aşama 7 — Ek puan özellikleri (Kapı 3 sonrası)

Sıra: **F18** (süre) → **F16** (fark haritası) → **F15** (ölçüm çizgileri) → **F17** (pafta) → **F19** (mobil) → **6 ek araç**.
Hepsi önceki bileşenlerin üzerine ucuza kurulur (sabit topolojide fark = vertex mesafesi).

---

## 13. Aşama 8 — Doğrulama ve testler

### 13.1 Otomatik testler (ön yüz)
- mm/derece testleri (Bölüm 11.3).
- Simetri testi: simetrik araçlarda sağ/sol yer değiştirme eşit.
- Aralık uçlarında ağ bütünlüğü: NaN yok, ters dönmüş (flipped) üçgen sayısı eşiğin altında, minimum üçgen alanı > 0.

### 13.2 Geometri doğrulaması (A3 için en değerli kontrol)
Dev setinde ±90° profil fotoğrafları var. İki koşul çalıştır:
- **Referans:** tüm görüntülerle (profiller dahil) model.
- **Test:** yalnızca ön + ±45° ile model.
Burun bölgesinde iki ağ arasındaki mesafeyi (Procrustes sonrası) ve profil eğrisi farkını hesapla. Bu bir **vekil ölçüt** (referans gerçek değil, daha bilgili bir tahmin). Yine de her iyileştirmeyi buna karşı ölç.

Ek olarak gözle: model profilini gerçek ±90° fotoğrafla üst üste bindir (yarı saydam) ve bak.

### 13.3 Genel test seti
Dev setindeki **her** kişiyi hattan geçir; sonuçları yan yana bir sayfada (kişi başına 6 görünüm) topla. Kişiler arası tutarlılık ve en kötü vaka listesi çıkar.

---

## 14. Aşama 9 — Ayrışma deneyleri (Kapı 4; yalnızca Kapı 1–3 sağlamsa)

**Kural:** Her deney ayrı dalda, ayrı notebook'ta. Ana hatta ancak Bölüm 13.2 ölçütünde **kanıtlanabilir iyileşme** varsa alınır. Zaman kutusu: deney başına en fazla 3 saat.

### 14.1 Burun bölgesi alt bölümleme
FLAME ağı seyrek. Yalnızca burun bölgesinde üçgenleri alt böl (UV korunur). Böylece düzenlemeler daha pürüzsüz, alttan görünüm daha iyi. Bölüm 7.3'te delikler yetersizse **öncelik yüksek.** Bölge ağırlıkları yeniden hesaplanır.

### 14.2 Burun rafinesi (kişiye özgülük)
Diferansiyel render ile burun vertexlerinin ofsetlerini optimize et. Kayıplar: fotometrik, tahmin edilen normaller, profil silüeti (varsa).
- Normal tahmini için DAViD (hızlı, ince yüz ayrıntısı) kullanılabilir; **lisansını kontrol et.**
- Optimizasyonu **iterasyon sayısıyla sınırla** (süre bütçesi). Burun dışına çıkmasını Laplacian düzenleyici ile engelle.
- **Kabul:** Bölüm 13.2 profil ölçütünde iyileşme + gözle daha iyi.

### 14.3 Doku optimizasyonu
Pişirilmiş dokuyu diferansiyel render ile fotoğraflara uydurarak iyileştir (kamera hizalama hatalarını telafi eder, dikişi azaltır). Üretken yöntem **yok.**

### 14.4 Profil üst üste bindirme (arayüz + doğrulama)
Modelin ±90° silüetini kullanıcının profil fotoğrafı üstüne yarı saydam çiz. Jüriye "benziyor" kanıtı.

### 14.5 Saç (en son, isteğe bağlı)
FLAME saçsız. Basit seçenek: saç bölgesi dokusu zaten fotoğraftan gelir. Hacim için VGGT nokta bulutundan saç kabuğu denemesi **spekülatif**, zaman kalırsa dene, çalışmazsa bırak.

### 14.6 Aşamalı sonuç (progressive)
Hızlı model göster, arka planda rafine ağ ile değiştir. **Kural açısından gri alan**, karmaşık. Baseline ve rafine kanıtlanmadan yapma; organizatöre sor.

---

## 15. Aşama 10 — Test günü protokolü (12:30–13:00)

### 15.1 Önceki akşam / sabah (provası)
- Laptopta Windows saatini **saniyeli** göster (görev çubuğu saati), uygulama içi kronometre açık.
- OBS veya benzeri ile **tam ekran kaydı** dene; kayıtta saat ve kronometre görünsün.
- Sunucuyu önceden başlat, **warm-up** yap (modeller GPU'da yüklü; ilk istek yavaş olmasın).
- Dev kişisi ile baştan sona **prova**: süre not et.
- Tüm kütüphaneler yerel (internetsiz çalışabilirlik testi).
- `scripts/run_test_person.sh` tek komutla: girdi klasörü → model.glb + changes.json.

### 15.2 12:30 — Kod dondurma
```bash
git add -A && git commit -m "freeze"
git tag v1.0-freeze
git push --tags
```
Bu etiketli sürümle çalış. Sonrasında kodu değiştirme.

### 15.3 12:30–13:00 — Üretim sırası
1. Ekran kaydını **başlat** (saat görünür).
2. **Kişi 1** fotoğraf ve videosunu yükle. Süre kronometresi ekranda. Model çıkınca dışa aktar (GLB + JSON).
3. Kişi 1 iyi ise **Kişi 2**, sonra **Kişi 3** (sıralı).
4. Her kişi için dosya adı: `kisi1_before.glb`, `kisi1_changes.json` gibi tutarlı.
5. Kayıt dosyasını durdur ve kaydet.

### 15.4 13:00 — Yükleme
`hackathon.prosicht.com`: 6 karakterli takım koduyla giriş; dosya türünü seçerek yükle. Dosya başı ≤ 2 GB, toplam ≤ 6 GB. **Panel 13:00'te kapanır; son 10 dakikaya bırakma.**
Yüklenecekler: ekran kaydı, sunum (PDF/PPTX), proje raporu, modeller + JSON, kaynak kod linki (repo), README.

### 15.5 Acil durum planı
| Sorun | Hamle |
|---|---|
| Kişi 1 > 10 dk | Yedek hat (daha az görünüm / daha düşük çözünürlük) |
| GPU belleği yetmez | Giriş görüntü sayısını azalt, fp16 |
| Colab oturumu koptu | Laptop yedek (önceden kurulmuş olmalı) |
| Video kareleri sorun çıkarıyor | Videoyu devre dışı bırak, yalnızca fotoğraflarla çık |
| Doku bozuk | Basit izdüşüm moduna düş |

---

## 16. Aşama 11 — Teslim: README, lisans, sunum, jüri soruları

### 16.1 README.md (zorunlu içerik)
- Kurulum adımları, **gereken donanım**, çalıştırma komutu
- Kullanılan modeller ve lisansları (**ticari olmayanlar işaretli**)
- Kısa mimari (Bölüm 2 şeması)
- Test sonuçları (süre tablosu, mm testleri)
- Sınırlar

### 16.2 LICENSES.md (doğrulayarak doldur)

| Bileşen | Lisans | Ticari? | Not |
|---|---|---|---|
| MediaPipe | Apache 2.0 | Evet | Rehberden |
| VGGT kodu | Ticari kullanıma uygun (askeri hariç) | Evet | Repo güncellemesi |
| VGGT-1B ağırlıkları | CC-BY-NC-4.0 | **Hayır** | Ticari için `VGGT-1B-Commercial` + başvuru |
| FLAME 2023 Open | CC-BY-4.0 | Evet | Atıf zorunlu |
| FLAME 2020/2023 (non-open) | Ticari olmayan | **Hayır** | Pixel3DMM kurulumu bunu ister |
| FLAME doku modeli | CC BY-NC-SA 4.0 | **Hayır** | Kullanılmıyor |
| Pixel3DMM kodu/ağırlıkları | **[DOĞRULA]** | ? | |
| VGGTFace | Üçüncü taraf bağımlılıklara tabi | ? | Repoyu kontrol et |
| pyfacer | **[DOĞRULA]** | ? | |
| PyTorch3D | **[DOĞRULA]** | ? | |
| nvdiffrast | **[DOĞRULA]** (NVIDIA'nın kendi lisansı olabilir) | ? | |
| DAViD | **[DOĞRULA]** | ? | Kullanırsan |
| Three.js, FastAPI | **[DOĞRULA]** (genelde MIT) | ? | |

### 16.3 Sunum (5–7 slayt, ≤ 5 dk)
1. Problem ve çözüm (demo ekran görüntüsü)
2. Mimari + kullanılan modeller + **neden**
3. Burunun **kişiye özgü** olması (ortalama değil) — nasıl sağladık
4. mm doğrulaması — test sonuçları
5. Hız ve donanım beyanı (Colab A100 / Kaggle T4 / Laptop 5050 — gerçek kullanımı yaz)
6. Lisans beyanı ve veri koruma (fotoğraflar paylaşılmadı, etkinlik sonunda silinecek)
7. Sınırlar ve geliştirme planı

### 16.4 Jüri soruları — cevap taslakları (**kendi gerçek sonuçlarınla doldur**)

| Soru | Cevabın çatısı |
|---|---|
| Hangi modeli hangi adımda? | Kalite: MediaPipe; geometri: VGGT+Pixel3DMM+VGGTFace; şablon: FLAME 2023 Open; doku: kendi izdüşüm kodumuz |
| Neden bu seçim, başka ne denendi? | Karşılaştırma tablosu (VGGTFace vs Pixel3DMM çoklu görüntü vs …) — **gerçekten denediklerini yaz** |
| Üzerine ne eklediniz? | Doku pişirme, burun araç sistemi, (varsa) rafine, doğrulama sistemi |
| Burun kişiye özgü nasıl? | Fotoğraf geometrisi + (varsa) profil/silüet rafinesi; ölçüt: Bölüm 13.2 sonuçları |
| mm doğru uygulandı mı? | Otomatik testler: slider X → ölçüm ΔX (tolerans); simetri ve bütünlük testleri. **Mutlak ölçek FLAME prior'ına dayanır** |
| Nerede yetersiz? | Dürüst liste (saç, mutlak ölçek, ışık, delikler vs.) |
| En çok süre nerede, donanım? | Süre tablosu (Bölüm 6.4) |
| Lisanslar, veri koruma? | LICENSES.md; fotoğraflar paylaşılmadı/silinecek |

---

## 17. Zaman çerçevesi (kapı bazlı, saatler göreli)

| Faz | Hedef | Çıkış kriteri |
|---|---|---|
| H0–H1 | Zemin (Bölüm 5) | Repo, indirmeler, dev seti hazır |
| H1–H4 | Ortam + geometri (Bölüm 6–7) | **Kapı 1**: FLAME topolojili ağ |
| H4–H9 | Kanonik + doku + GLB (Bölüm 8–9) | **Kapı 2**: dokulu GLB tarayıcıda |
| H4–H14 | Paralel: ön yüz + araçlar (Bölüm 11) | **Kapı 3**: 6 araç + karşılaştırma + dışa aktarma |
| H14–H19 | Ek özellikler + doğrulama (Bölüm 12–13) | Testler yeşil |
| H14–H21 | Ayrışma deneyleri (Bölüm 14), zaman kutulu | Ölçülmüş iyileşme varsa ana hatta |
| H21–H23 | Prova, README, sunum, yedek video (Bölüm 15–16) | Tam prova tamam |
| H23–kod dondurma | Dondurma hazırlığı | Etiket atıldı |

> Kapı geçilmezse **sonraki kapıya iyimser geçme.** Yedek plana düş. Her kararı `docs/decisions.md`'ye yaz.

---

## 18. Risk tablosu

| Risk | Olasılık/etki | Önlem |
|---|---|---|
| Kurulum zinciri uzun (Pixel3DMM + VGGT + VGGTFace) | Yüksek/yüksek | Kurulumu ilk iş yap; ortamı paketleyip Drive'a koy |
| Laptop 5050'de PyTorch3D/nvdiffrast derlenmez | Orta/orta | 2 saat sınırı; laptop yalnızca ön yüz/test |
| Colab oturumu/tünel | Orta/yüksek (test günü) | Test makinesini Kapı 2'de kararlaştır, yedeği hazırla |
| VGGTFace çıktı topolojisi beklentiyi karşılamaz | Bilinmiyor/yüksek | Kapı 1'de incele; Pixel3DMM çoklu görüntü yedeği |
| Burun delikleri yetersiz | Bilinmiyor/orta | İlk çıktıda alttan bak; alt bölümleme (14.1) |
| Doku kayması (kamera konvansiyonu) | Orta/yüksek | Tek kamera örtüşme testi (9.3) |
| Mutlak mm bilinemez | Kesin/orta | FLAME prior'ı, sunumda açıkça belirt |
| Süre > 10 dk | Düşük-orta/felaket | Yedek hat, girdi azaltma |
| Lisans karmaşası | Orta/orta | LICENSES.md'yi baştan doldur |

---

## 19. Ek: AI prompt kütüphanesi (kısa şablonlar)

**Hata ayıklama:**
```
Şu hata alıyorum: <tam hata metni>. Komut: <komut>. Ortam: <donanım/Python/torch sürümü>.
Önce hatanın olası nedenlerini sırala ve her biri için ayırt edici bir kontrol komutu ver; sonra en olası olanı düzelt.
Tahmin yürütme; repo kaynak kodunu ve README'yi oku.
```

**Kod inceleme:**
```
Aşağıdaki kodu mm/derece tutarlılığı, birim hataları (metre/milimetre), eksen konvansiyonu (x sağ, y yukarı, z ileri) ve NaN riski açısından incele. Bulduğun her sorun için minimal bir test yaz.
```

**Performans:**
```
Bu fonksiyonu profil et (aşama başına süre), darboğazı bul, ölçüm olmadan optimizasyon önerme. Önce/sonra süreleri tablo olarak ver.
```

**Doğrulama:**
```
Şu çıktı için otomatik doğrulama yaz: <çıktı>. Başarı kriteri: <sayısal eşik>. Başarısızsa neyi yazdıracağını belirt.
```

---

## 20. Ek: Kaynaklar (bu rehberin dayandığı)

- Hackathon Yarışma Raporu ve Puanlama Rehberi (verilen dosyalar)
- VGGTFace: arXiv 2511.20366, kod: `github.com/grignarder/vggtface`
- Pixel3DMM: `github.com/SimonGiebenhain/pixel3dmm`, arXiv 2505.00615
- VGGT: `github.com/facebookresearch/vggt` (lisans notları README'de)
- FLAME: `flame.is.tue.mpg.de` (model/doku lisansları)
- PyTorch Blackwell (sm_120) desteği: PyTorch ≥ 2.7 + CUDA ≥ 12.8
- DAViD (opsiyonel normal tahmini): `microsoft.github.io/DAViD`

**Son söz:** Bu belge bir **harita**, garanti değil. Kapıları (gate) ciddiye al, her adımın kabul kriterini çalıştırarak geç, bilmediğin her şeyi ilk saatlerde deneyerek öğren.
