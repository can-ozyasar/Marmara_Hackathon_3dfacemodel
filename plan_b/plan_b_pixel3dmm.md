# PLAN B — Pixel3DMM + VGGTFace (Yüksek doğruluk çekirdeği, iki aday)

> **Ekip:** B1 (Colab A100) + B2 (Kaggle T4). Plan B'nin yerel GPU'su yok; bütün kurulum, ölçüm ve test günü üretimi bulutta.
> **Kod dondurma:** 6 Aralık 12:30 · Hazırlanma: 5 Aralık 2026, 15:24
> **Güncelleme 1:** Plan C (arkadaşın VGGTFace rehberi) bu plana **B‑V adayı** olarak katıldı.
> **Güncelleme 2 (5 Aralık):** RTX 5050 plandan çıktı; Plan B yalnız **Colab A100 + Kaggle T4** kullanır. Takım kararıyla KVKK kısıtı kaldırıldı: geliştirme seti Colab ve Kaggle'da işlenebilir. WSL, Blackwell (sm_120) ve cu128 uyarlaması artık gerekmiyor.
> Paralel yürüyen diğer plan: Plan A (ayrı ekip). Ortak sözleşme, API ve araçlar: `ortak_sozlesme.md`. Puanlama: `hackathon_puanlama_rehberi.md`.
> VGGTFace ayrıntıları: `Hackathon_3D_Burun_Uygulama_Rehberi.md`. **Çelişki olursa bu dosya geçerlidir** (özellikle test makinesi ve araç tanımları).
> **Uygulamaya hazırlık:** VGGTFace ve Pixel3DMM'in README'leri ve kodları okundu. Komutlar, girdi biçimi, çıktı dosyaları ve gereken yamalar §3.5, §4 ve §4.5'e işlendi. VGGTFace şablonu `assets/flame_template.ply` (1372 vertex'lik yüz parçası). VGGTFace **kamera kaydetmiyor** ve girdiyi **PNG** bekliyor.

---

## 1. Amaç ve yaklaşım

İki ekip iki farklı 3D yüz çekirdeği geliştiriyor. 07:00'deki ölçümle daha doğru (benzerlik + hız) olan Kişi 1 için seçilecek. Diğeri Kişi 2/3 üretimine ve yedek olarak ayrılacak, yani emek boşa gitmeyecek.

**Plan B'nin fikri:** B ekibi **tek bir kurulum betiğiyle** Colab'da ve Kaggle'da aynı Linux ortamını kurar ve bu ortamda **iki aday** dener. 00:00'da iyi olanı B'nin adayı olarak seçer.

| Aday | Yöntem | Neden |
|---|---|---|
| **B‑P** (güvenli aday) | [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm) çoklu fotoğraf modu: her piksel için yüz yüzeyinin UV koordinatı ve normali tahmin edilir, FLAME kafa şablonu bunlarla oturtulur | Resmî çoklu fotoğraf modu var. ~1,5 yıllık, ~547 yıldızlı repo. **Tam FLAME kafası** üretir |
| **B‑V** (yükseltme adayı) | [VGGTFace](https://github.com/grignarder/vggtface): VGGT kameraları ve nokta haritası + Pixel3DMM UV tahmini + topolojiye duyarlı demet ayarlaması (bundle adjustment) | Yüz yüzeyinde en düşük hata: H3DS'de **1,18 mm** (aynı tabloda Pixel3DMM 1,69 mm). RTX 4090'da 16 görüş **< 10 sn** |

**Neden ikisi bir arada:** VGGTFace'in ilk kurulum adımı zaten Pixel3DMM'i kurmak; UV tahmin ağı oradan geliyor. B‑P çalıştıktan sonra B‑V için ek iş VGGT ağırlığı, birkaç Python paketi ve küçük yamalar (§4.5). **B‑P bitmeden B‑V'ye zaman harcanmaz.** B‑P kendi başına teslim edilebilir bir çekirdek.

**Neden güveniyoruz:**
- **Pixel3DMM:** Mayıs 2025'ten beri açık kod, resmî çoklu fotoğraf örneği (`media/example_multi_images`), FLAME 2023 desteği. Bilinen sorunlar issue'larda belgelenmiş (§3.4).
- **Bulut GPU'ları README'nin kendi yolunda:** A100 (sm_80) ve T4 (sm_75), README'deki `TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6+PTX"` listesinde. CUDA 11.8 yolu değiştirilmeden izlenir.
- **VGGTFace:** hakemli makale (AAAI 2026, arXiv Kasım 2025), ölçümleri yayımlanmış. **Ama topluluk kullanımı az** (25 yıldız, tek geliştirici). Bu yüzden B‑V **zaman kutulu bir yükseltme**: 22:00'ye kadar Colab'da geliştirme setinde çalışmazsa bırakılır.
- Yazar README'de yeni projesi UVFaceFusion'a (VGGTFace2, SIGGRAPH Asia 2026) yönlendiriyor. Çok yeni ve denenmemiş olduğu için **kullanılmaz**.
- 2026'da çıkan yeni makaleler (Skullptor, UIKA, MeshLAM, Face Anything) "denenmemiş" oldukları için bilerek seçilmedi.

**Zayıf yanları:**
- **Test günü buluta bağlı:** Colab oturumu, A100 bulunabilirliği, Colab işlem birimi ve salon interneti. Her birinin yedeği §6'da.
- **Kurulumu zor:** pytorch3d ve nvdiffrast derlenmeli. B‑V buna pycolmap, largesteps, open3d ve pyfacer ekler. Python 3.9 gerektiği için Colab'ın kendi Python'u değil, ayrı bir ortam kullanılır (§3.1).
- **B‑P yavaş:** VGGTFace makalesine göre Pixel3DMM tek fotoğrafta RTX 4090'da bile ~70 sn sürüyor. A100'de çoklu fotoğraf modu büyük olasılıkla 1–4 dk.
- **B‑V yalnız yüz bölgesini üretir.** Şablon `assets/flame_template.ply`: 1372 vertex ve 2600 üçgenlik bir yüz parçası (tam FLAME kafası 5023 vertex). Yüklenirken bir kez 1→4 alt bölünür (~5000 vertex, makaledeki sayı). Ağız içi vertex'leri kayıttan önce silinir. Kafa arkası, saç ve boyun yok; burun deliklerinin ayrıntısı ilk çıktıda alttan bakılarak kontrol edilir. Bu yüzden **tam kafa tamamlama** (§4.3) B‑V için zorunlu.
- **B‑V kamera kaydetmiyor** ve birkaç yerde sessizce hata yutuyor. Kullanılabilmesi için küçük yamalar şart (§4.5).
- Lisansların çoğu ticari kullanıma kapalı.

**Hedef süre (gerçekçi, A100'de, yüklemeden düzenlenebilir modele, ağ dahil):**
- **B‑P:** < 5 dk (**+5**), iyi ayarla < 3 dk (**+10**). +20 beklenmez.
- **B‑V:** kalıcı süreçle tahminen 30–60 sn. < 1 dk tutarsa **+20**, tutmazsa +10. İlk ölçüm 22:00'de.
- **T4'te** (Kaggle) iki aday da A100'den 2–4 kat yavaş beklenir. T4 Kişi 1 için değil, Kişi 2/3 ve yedek içindir.

### Bileşenler ve lisanslar (hepsi README'de ⚠️ ile işaretlenecek)

| Bileşen | Aday | Görev | Lisans |
|---|---|---|---|
| Pixel3DMM | B‑P, B‑V | UV + normal tahmini (B‑V yalnız UV'yi kullanır), FLAME oturtma | **CC‑BY‑NC 4.0** |
| FLAME 2023 (no_jaw) + FLAME 2020 | B‑P | Pixel3DMM ve MICA şablonu | FLAME araştırma lisansı (**NC**) |
| FLAME 2023 Open | B‑V | Tam kafa tamamlama (§4.3); Plan A ile aynı dosya | CC‑BY‑4.0 |
| MICA | B‑P | Kimlik önseli (`ignore_mica=True` ile kapalı) | **NC** |
| facer / pyfacer (FaRL) | B‑P, B‑V | Yüz bölütleme | Kontrol edilecek |
| PIPNet | B‑P | Landmark | MIT |
| pytorch3d / nvdiffrast | B‑P, B‑V | Render, en yakın komşu | BSD / **NVIDIA NC** |
| VGGT‑1B ağırlıkları | B‑V | Kamera + nokta haritası | Orijinali **NC**; `VGGT-1B-Commercial` başvuru formuyla |
| VGGTFace kodu | B‑V | Demet ayarlaması, mesh | **MIT** (2026). Ama Pixel3DMM UV ağı ve VGGT ağırlığı yüzünden zincir fiilen **NC** |
| pycolmap, largesteps, open3d, scikit-learn | B‑V | Demet ayarlaması, düzgün mesh optimizasyonu, mesh işleme, komşuluk | Kurulumda sürüm sürüm doğrulanacak |
| cloudflared | Sunum katmanı | Colab sunucusunu laptop tarayıcısına açan tünel (§3.7) | Apache 2.0 |

> Hackathon kuralları ticari olmayan lisansa izin veriyor; yeter ki README'de işaretlensin. Ama ürün hakkı Pro Sicht'e geçeceği için, kalite eşitse Plan A lehine bir eşitlik bozucu sayılır.

---

## 2. Makine dağılımı

| Kişi | Makine | Ana iş |
|---|---|---|
| **B1** | **Colab Pro, A100** (ucuz işler için L4/T4) | Kurulum betiği, B‑P ve B‑V'yi çalıştırmak, geliştirme seti ölçümleri, hız çalışması, **test günü üretimi** |
| **B2** | **Kaggle, T4** + kendi laptopu (kod yazımı, GPU gerekmez) | Aynı betikle Kaggle kurulumu, geliştirme setinin toplu işlenmesi, parametre taramaları; `core_b/` kodları (§4.1, §4.3–4.5), Colab sunucusu ve tünel (§3.7) |

- **Tek kurulum betiği:** `core_b/setup_cloud.sh` iki platformda da aynı ortamı aynı yola (`/opt/p3dmm`) kurar. Colab'da çözülen her sorun Kaggle'a otomatik geçer.
- **Veri:** Geliştirme seti ve takım fotoğrafları Google Drive'da özel bir klasöre (`hack/data/`) ve Kaggle'da **özel (private)** bir veri setine yüklenir. Paylaşım bağlantısı açılmaz, repoya girmez, etkinlik sonunda iki yerden de silinir (§10).
- **Colab işlem birimi bütçesi:** A100 saatte yaklaşık 11–15 birim harcar (Colab'ın Kaynaklar panelinde görünür). Colab Pro'nun 100 birimi ~7–9 saat A100 eder. Kurallar:
  - 15:30'da kalan birim kontrol edilir ve `docs/decisions.md`'ye yazılır.
  - Kurulum ve hata ayıklama **T4 veya L4** çalışma zamanında yapılır. Derlenen eklentiler üç mimariyi de kapsadığı için ortam A100'de aynen çalışır.
  - A100 yalnız süre ölçümü, karar ölçümleri ve test günü için açılır. İş bitince çalışma zamanı **silinir** (yalnız sekme kapatmak birim harcamaya devam ettirir).
  - **10:30–13:00 için en az 30 birim** ayrılır. 02:00'de kalan birim 45'in altındaysa hız taraması Kaggle'a kayar.
- **Kaggle kotası:** haftada ~30 GPU saati, oturum başına en fazla 12 saat. "T4 x2" seçilir (P100 eski mimari, README listesinde yok). İnternet ancak telefonla doğrulanmış hesapta açılır.

**Uyku vardiyası:** B1 01:00–03:00, B2 03:00–05:00. Aynı anda uyunmaz. B1 uyurken A100 çalışma zamanı silinir; gerekiyorsa B2 Kaggle'da devam eder.

---

## 3. Kurulum (en riskli kısım, 15:30–20:00)

Pixel3DMM'in kurulum betikleri Linux için yazılmış (`.sh`, `make.sh`); Colab ve Kaggle zaten Ubuntu. Sıra her platformda aynı: **önce B‑P (§3.1–3.4), sonra B‑V eklentisi (§3.5).** Kurulum Colab'da yazılır ve denenir, Kaggle'da aynı betikle tekrarlanır.

### 3.1 Ortam: Python 3.9, ayrı bir conda ortamında
- Colab ve Kaggle'ın kendi Python'u 3.11+. Pixel3DMM README'si **Python 3.9 + CUDA 11.8** conda ortamı istiyor. Colab'ın Python'una dokunulmaz; **micromamba** ile ayrı ortam kurulur:
  ```bash
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local bin/micromamba
  micromamba create -y -p /opt/p3dmm python=3.9
  # README'deki conda kanalı ve CUDA 11.8 paketleri (cuda-nvcc, cudart, cublas, cusparse, cusolver, curand, cccl) aynı komutla bu ortama
  export TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6+PTX" FORCE_CUDA=1 MAX_JOBS=4
  micromamba run -p /opt/p3dmm pip install ...        # README'deki pip adımları
  ```
- Bütün betikler `micromamba run -p /opt/p3dmm python ...` ile çalıştırılır.
- `FORCE_CUDA=1`: pytorch3d derlemesi GPU görmese de CUDA çekirdeklerini derler. Böylece ortam ucuz bir çalışma zamanında kurulup A100'de kullanılabilir.
- **Ortam paketleme:** Kurulum bitince `tar -czf <Drive>/hack/env_p3dmm.tgz -C /opt p3dmm`. Yeni oturumda geri açmak birkaç dakika sürer; oturum koparsa baştan kurulmaz. Ortam hep aynı yolda (`/opt/p3dmm`) durduğu için conda yol sorunu çıkmaz. Kaggle'a aynı arşiv özel veri seti olarak yüklenir. Kaggle'da açılan arşiv çalışmazsa betik orada baştan çalıştırılır.
- `TORCH_HOME`, `HF_HOME` ve ağırlık klasörleri de Drive'daki `hack/weights/` altından bağlanır; ağırlıklar bir kez indirilir.
- **T4:** bf16 desteklemez. VGGT kendi kodunda GPU'ya göre bf16/fp16 seçiyor; Pixel3DMM tarafında fp16 veya fp32 kullanılır.

### 3.2 Colab'a özgü kurallar (B1)
- **Kurulum T4 veya L4 çalışma zamanında**, ölçüm A100'de (§2 bütçe).
- **Boşta kalma:** Colab, sekmeyle etkileşim olmazsa oturumu kapatabilir. Uzun işlerde sekme açık ve önde tutulur. Gece boyunca Colab'a güvenilmez; uzun toplu işler Kaggle'a verilir.
- **A100 her zaman verilmeyebilir.** A100 çıkmazsa sırayla L4, sonra T4 seçilir (mimarileri listede ya da PTX ile çalışır). Hangi GPU'yla ölçüldüğü her süre kaydına yazılır.
- **`torch.compile`:** Pixel3DMM varsayılan olarak `COMPILE=True` ile çalışır. İlk denemelerde `COMPILE=False` kullanılır (derleme hatalarını ayırmak için). Hız ölçümü kalıcı süreçte iki ayarla da yapılır. Derleme ilk çağrıda zaman alır; test günü bu ısınma çağrısı 12:30'dan önce yapılır.

### 3.3 Her iki platformda ortak adımlar
- `pip install -e .` (README'de "pip instal" yazım hatası var).
- `install_preprocessing_pipeline.sh` için **bilinen tuzaklar:**
  - `git clone git@github.com:...` satırları (facer, MICA) SSH anahtarı ister. Önceden `https://github.com/...` ile değiştirin.
  - Ağırlıklar `gdown` ile Google Drive'dan iniyor ve **kota hatası** verebilir (repoda "Weights download" konulu kapanmış bir issue var). Dosyalar tarayıcıdan indirilip Drive'daki `hack/weights/` klasörüne ve Kaggle veri setine **yedeklenmeli**:
    - `pretrained_weights/uv.ckpt`
    - `pretrained_weights/normals.ckpt`
    - PIPNet `snapshots/WFLW/pip_32_16_60_r18_l2_l1_10_1_nb10/epoch59.pth`
  - PIPNet'in `FaceBoxesV2/utils/make.sh` derlemesi (Cython) gerekir; `build-essential` Colab ve Kaggle'da kurulu.
- **FLAME:** FLAME 2023 (ve MICA için FLAME 2020) FLAME hesabıyla indirilir. A1'in hesabından alınan dosyalar `src/pixel3dmm/preprocessing/MICA/data/` altına konur. Takipçi maskeleri `FLAME2020/FLAME_masks/FLAME_masks.pkl` yolundan okuyor; maske dosyası oraya da konur. B‑V'nin tam kafa tamamlaması için **FLAME 2023 Open** ve `FLAME_masks.pkl` de A1'den alınır. FLAME dosyaları Drive'a ve Kaggle'a **özel** olarak yüklenir; lisansı yeniden dağıtıma izin vermez.
- `~/.config/pixel3dmm/.env` yolları ayarlanır: `PIXEL3DMM_CODE_BASE`, `PIXEL3DMM_PREPROCESSED_DATA`, `PIXEL3DMM_TRACKING_OUTPUT`. Çıktılar `/content` (Colab) veya `/kaggle/working` (Kaggle) altına yazılır, Drive'a değil. Drive üzerinden okuma-yazma yavaş ve süre ölçümünü bozar.
- **PyTorch sürümü:** README'nin sürümü korunur. Daha yeni bir PyTorch'a geçmek gerekirse (2.6+), `torch.load` artık varsayılan olarak `weights_only=True`; repodaki issue #12 bu. Ağırlık yükleyen satırlara `weights_only=False` eklenir.

### 3.4 Pixel3DMM'in bilinen açık issue'ları
- **#6:** eksik `uv_valid_verty_noEyes_debug.npy` dosyası
- **#13:** ön işlemede `p3dmm/normals/00000.png` bulunamadı hatası
- **#17:** "kafa tepesi aşırı yüksek, boyun pozu hatalı" → `include_neck=False` kullanılır; kafa tepesi görsel olarak kontrol edilir

### 3.5 B‑V eklentisi: VGGTFace (B‑P örneği çalıştıktan sonra)
1. `git clone https://github.com/grignarder/vggtface` → `third_party/vggtface`. Repo VGGT kodunu kendi içinde taşıyor (`third_party/vggt`); VGGT ayrıca kurulmaz. Çalışılan commit numarası README'ye yazılır.
2. Pixel3DMM kurulumu aynen kullanılır. VGGTFace'in README'si: `install_preprocessing_pipeline.sh` çalışırken **yalnız UV tahmin ağırlıkları** gerekli, `download_flame2023.sh` gerekmez. B‑P için ise ikisi de gerekli; ortam ortak olduğu için tümü kurulur.
3. **VGGT ağırlığı:** [facebookresearch/vggt](https://github.com/facebookresearch/vggt) sayfasındaki checkpoint (Hugging Face `facebook/VGGT-1B`, `model.pt`, ~5 GB) doğrudan Colab'a indirilir (bulutun bağlantısı hızlı). Adı `vggt_weights.pt` yapılıp `third_party/vggtface/pretrained_weights/` altına ve Drive'daki `hack/weights/` klasörüne konur.
   - Ticari sürüm (`VGGT-1B-Commercial`) için Hugging Face başvuru formu 15:30'da doldurulur. Onay gelene kadar orijinal ağırlık kullanılır ve README'de NC olarak işaretlenir.
4. **Paketler:** pyfacer, [facer reposundaki](https://github.com/FacePerceiver/facer) talimatla kurulur. Ardından `pip install pycolmap largesteps open3d scikit-learn pandas trimesh matplotlib tqdm`. Repoda `requirements.txt` yok; Python ve CUDA sürümü de yazılmamış. Çalışan sürümler `requirements-b.txt` dosyasına yazılır. Python 3.9 ile uyumsuz bir paket çıkarsa VGGTFace için `/opt/vggtface` adında ikinci bir ortam (Python 3.10) kurulur; UV ağı aynı ağırlıklarla orada da çalışır.
5. **Bilinen hata:** `forward() got an unexpected keyword argument 'bbox_scale_factor'` → `preprocess.py` içindeki `bbox_scale_factor=1.25` argümanı silinir (pyfacer sürüm farkı).
6. **Yeniden yükleme sorunu:** Yazarın notuna göre demo her çalıştırmada bazı bileşenleri yeniden yüklüyor. Toplu modda (`--BASE_PATHS a,b`) VGGT bir kez yükleniyor, ama ön işleme (facer, UV ağı) ayrı betik. Süre ölçümleri **kalıcı süreçle** alınır (B‑L2), yoksa süre yanıltıcı biçimde uzun çıkar.
7. **Bellek:** A100'de (40/80 GB) sorun beklenmez. T4'te (16 GB) VGGT'nin 16 görüşteki bellek kullanımı ölçülür. Sığmazsa sırayla:
   - fp16
   - yüz kırpma
   - görüş sayısını 16 → 12 → 8'e indirme
   - UV ağı ile VGGT'yi aynı anda değil, sırayla belleğe alma
8. **Smoke test:**
   - import'lar çalışıyor
   - `torch.cuda.get_arch_list()` içinde `sm_75` ve `sm_80` var
   - VGGT 3 görüntüyle ileri geçişi tamamlıyor
   - bir kişide VGGTFace uçtan uca çalışıyor

### 3.6 Git/Kalma noktaları

| Saat | Makine | Koşul | Olmazsa |
|---|---|---|---|
| **18:30** | Colab | B‑P: `media/example_multi_images` örneği README'deki komutla uçtan uca çalışıyor; ortam Drive'a paketlendi | §6 |
| **20:00** | Colab + Kaggle | Ortam yeni bir Colab oturumunda Drive'dan < 10 dk'da geri açılıyor (oturum kopması provası). B‑P Kaggle T4'te de çalışıyor | Kaggle olmazsa yalnız Colab'la devam; Colab geri açılış olmazsa betik hızlandırılır |
| **22:00** | Colab | B‑V: geliştirme setinden 1 kişide çalışıyor; çıktı formatı not edildi (§4.2); süre ölçüldü | B‑V bırakılır, B‑P ile devam |
| **23:30** | Colab + laptop | **Test yolu:** laptop tarayıcısı tünelden Colab sunucusuna fotoğraf yüklüyor, GLB geri geliyor (§3.7) | Yedek yollar (§3.7); hiçbiri olmazsa B Kişi 1'e aday olamaz |

Her geçilen kapıda `git tag` atılır (`b-g1`, `b-g2`, `b-v1`, `b-t1`) ve sonuç `docs/decisions.md` dosyasına yazılır.

### 3.7 Test günü yolu: Colab'da sunucu, laptopta tarayıcı (B2)
Model üretim süresi "yüklemeden düzenlenebilir modele" ölçülüyor ve ekran kaydı laptopta alınıyor. Bu yüzden Plan B'nin ürünü de Plan A'nınkiyle **aynı arayüzle** çalışır; tek fark sunucunun Colab'da olması.

1. **İki süreç, Colab'da:**
   - **Çekirdek işçisi** (`core_b/worker.py`, `/opt/p3dmm` ortamında): modelleri bir kez yükler, `127.0.0.1:8001` üzerinden `inputs/` klasörü yolunu alır, `core/` klasörünü yazar.
   - **Ürün sunucusu** (Plan A'nın `product/server.py`, Colab'ın kendi Python'unda): `--core b-p` veya `--core b-v` ile çekirdek işçisini çağırır. Doku, araçlar, GLB ve `web/dist` aynen Plan A'daki gibi.
   - `web/dist` laptopta derlenip Drive'a konur; Colab'da Node gerekmez.
2. **Tünel:** `cloudflared tunnel --url http://localhost:8000` geçici bir `https://….trycloudflare.com` adresi verir. Laptop tarayıcısı bu adrese bağlanır. Hesap gerekmez. Adres her başlatmada değişir; 11:30'da alınan adres test laptopuna not edilir.
3. **Yedek 1:** Colab'ın kendi port vekili (`google.colab.kernel.proxyPort(8000)`). Yalnız aynı Google hesabıyla açık tarayıcıda çalışır; test laptopunda o hesap açık olmalı.
4. **Yedek 2 (defter akışı):** Fotoğraflar Colab defterine hücreden yüklenir, çekirdek çalışır, `core/` klasörü zip olarak indirilir. Laptoptaki yerel ürün katmanı (`--core-dir`) doku ve araçları üretir. Süre ölçümüne elle adımlar da girer.
5. **Süreye etkisi:** fotoğraf yükleme birkaç MB, GLB indirme 10–30 MB. İyi internette toplam birkaç saniye. Salon internetiyle ve telefon paylaşımıyla ayrı ayrı ölçülür (10:30 provası).

---

## 4. Çalıştırma

### 4.1 B‑P: Pixel3DMM çoklu fotoğraf modu (README'deki resmî komut)

```bash
python scripts/run_preprocessing.py --video_or_images_path <foto_klasoru>
python scripts/network_inference.py model.prediction_type=normals video_name=<ad>
python scripts/network_inference.py model.prediction_type=uv_map  video_name=<ad>
python scripts/track.py video_name=<ad> iters=100 global_iters=1500 include_neck=False \
  w_exp=0.1 use_mouth_lmk=False w_shape=0.01 w_shape_general=0.001 \
  normal_super=2000.0 sil_super=1000.0 use_flame2023=True ignore_mica=True is_discontinuous=True \
  save_meshes=True
```
`save_meshes=True` README komutunda yok; mesh dosyası yazılsın diye bizim eklememiz (kodda tanımlı ayar). Komutlar `micromamba run -p /opt/p3dmm` ile çalıştırılır.

- README'deki örnek komutta `iters` iki kez yazılmış; ikincisinin `global_iters` olması gerektiği varsayıldı. **İlk denemede doğrulanmalı.**
- Ağ girdisi 512×512 kare kırpımdır. Normal tahminleri FLAME koordinat sisteminde verilir, kamera uzayında değil.
- **Çıktılar (koddan doğrulandı):** `{PIXEL3DMM_TRACKING_OUTPUT}/{video_name}_nV{görüş sayısı}…/` altına yazılır (klasör adına ayar ekleri gelir).
  - `checkpoint/{kare:05d}.frame`: `torch.save` sözlüğü. `flame` anahtarında `shape`, `exp`, `R`, `t` ve diğerleri; `camera` anahtarında `R_base_*`, `t_base_*`, `fl`, `pp`. `torch.load(..., weights_only=False)` ile okunur.
  - `mesh/{kare:05d}.ply` ve `mesh/canonical.ply`: yalnız `save_meshes=True` verilirse yazılır. **Komuta bu eklenir.**
  - `result.mp4`: görsel kontrol videosu. Ayrı bir kamera dosyası yok.
- **Sözleşmeye çevirici (`core_b/p3dmm_to_contract.py`, B2):** `.frame` dosyalarından mesh ve kameralar okunur, §4.4'e göre çevrilir. `fl` ve `pp`'nin birimi (piksel mi, normalize mi) repodaki `scripts/viz_head_centric_cameras.py --DO_PROJECTION_TEST` ile doğrulanır.

**Ayar parametreleri:**
- Hız ↔ doğruluk: `iters`, `global_iters`, `early_stopping_delta`
- Kayıp ağırlıkları: `uv_map_super`, `normal_super`, `sil_super`
- Düzenlileştirme: `w_exp`, `w_shape`, `w_shape_general`
- Diğer: `use_mouth_lmk`, `include_neck`

### 4.2 B‑V: VGGTFace (README'deki komutlar, birebir)

```bash
python preprocess.py --image_folder <girdi_klasoru> --output_folder <onislem_klasoru>
python vggtface_infer.py --BASE_PATHS <onislem_klasoru>            # birden çok kişi: a,b,c (VGGT bir kez yüklenir)
```
- **Ek argümanlar** (README'de yok, koddan): `--KNN` (5), `--mx_reproj_error` (8.0), `--min_inlier_per_frame` (256), `--n_iters_topBA` (1). Hız/doğruluk taramasında bunlar kullanılır.
- **Ön işleme ne yapıyor:**
  - Görüntüyü ortadan kare kırpıp 518×518'e küçültüyor. Kırpım bilgisini **kaydetmiyor**.
  - UV haritasını 512×512'de tahmin ediyor.
  - facer ile yüz maskesi çıkarıyor.
  - Çıktılar: `mv_image/<ad>`, `uv/<ad>_uv.npy`, `mask/<ad>.npy`.
- **Girdi kuralları (koddan doğrulandı):**
  - Yükleyici görüntüleri **`.png` uzantısıyla** okuyor (kodda sabit). JPG verilirse bozulur. Plan A'nın `product/inputs.py`'si girdileri zaten PNG yazıyor.
  - Görüş sırası **dosya adlarının metin sıralaması**. `00_on.png`, `01_sag45.png`, … adlandırması bu sırayı doğru kurar.
  - Kod yalnız **ilk 16 görüşü** kullanıyor. Önce 3 zorunlu fotoğraf, sonra ±90°, en son en iyi video kareleri.
  - Ortadan kare kırpım yüzü küçük bırakabilir. Bu yüzden görüntüler önce **baş merkezli kare** olarak bizim tarafımızda kırpılır (MediaPipe kutusu × ~2) ve kırpım kutusu kaydedilir (§4.4).
- **Çıktı:** her klasörde `result.ply` (Open3D; yalnız vertex ve üçgen, **UV yok**). Ağız içi vertex'leri silinmiş. **Kameralar diske yazılmıyor.** Bellekte 3×4 OpenCV dışsal matris (kameradan dünyaya değil, dünyadan kameraya) ve `SIMPLE_PINHOLE` içsel matris (518×518) var.
- **İlk çalıştırmada not edilecekler:**
  - `result.ply`'nin vertex sayısı
  - ölçek (iç göz köşeleri arası ~3 cm civarında mı?)
  - **alttan bakış:** burun delikleri ne kadar ayrıntılı? Bu, §4.3'teki delik koruma adımının ne kadar gerekli olduğunu belirler

### 4.3 B‑V için zorunlu: tam kafa tamamlama (`core_b/complete_head.py`, B2 yazar)
VGGTFace yalnız yüz verir. Sözleşme ve rapor ise tam kafa ister (A5: "kafa döndüğünde yassı kalmayacak"). Çözüm, VGGTFace yüzünü FLAME 2023 Open tam kafasına taşımak. Sonuç FLAME topolojisinde (5023 vertex) olduğu için ürün katmanı (doku, araçlar, dışa aktarma) **değişmeden** çalışır.

1. **Bir kerelik eşleme (ilk saatte):**
   - VGGTFace şablonu `assets/flame_template.ply` (1372 vertex) bir FLAME yüz parçası. Yükleme anındaki 1→4 alt bölme deterministik. Bu yüzden alt bölünmüş şablon bir kez üretilir ve ağız içi silindikten sonraki vertex listesi (§4.5 yama 2) kaydedilir. Böylece her kişinin `result.ply`'si aynı vertex sırasında olur.
   - Şablonun FLAME ortalama kafasıyla aynı koordinatta olup olmadığı kontrol edilir: iki mesh üst üste konur, Hausdorff mesafesi < 1 mm olmalı.
   - **Öyleyse:** FLAME'in yüz maskesindeki (`FLAME_masks.pkl` → `face`) her vertex için alt bölünmüş şablon üzerinde en yakın üçgen ve barisentrik koordinatlar bir kez hesaplanıp kaydedilir.
   - **Değilse:** aynı şey önce hizalama (Procrustes + ICP) yapılarak hesaplanır.
2. **Kişi başına uydurma (birkaç saniye):**
   - VGGTFace çıktısından, barisentrik eşlemeyle, FLAME yüz vertex'lerinin hedef konumları okunur.
   - Bu hedeflere benzerlik dönüşümü (Umeyama) ve FLAME şekil katsayıları β, en küçük kareler + şekil önseliyle oturtulur.
   - Sonuç yüzle uyumlu tam bir kafadır; arka kafa, kulaklar ve boyun FLAME'den gelir.
3. **Yüz değiştirme ve dikişsiz harmanlama:**
   - Yüz bölgesindeki vertex'ler VGGTFace konumuna çekilir.
   - Maske sınırından içeriye doğru ~10–15 mm'lik bir bantta jeodezik mesafeye göre smoothstep ağırlıkla harmanlanır: `p = w·p_vggtface + (1 − w)·p_flame`.
   - Böylece yüz ile kafa arasında basamak oluşmaz.
4. **Burun deliği koruma:** Şablonda burun delikleri sığ veya kapalı olabilir; bu, delikleri düzleştirir. Burun deliği iç bölgesindeki vertex'lerde `w = 0` yapılır, derinlik oturtulmuş FLAME'den gelir. Bu bölge, Plan A'nın vertex seçme aracıyla işaretlenen `nostril` bölgesidir (`assets/template/anchors.json`).
5. **Çıktı:** §7'deki sözleşme klasörüne yazılır. Kameralar aynı benzerlik dönüşümüyle taşınır (§4.4).

**Kabul testi:**
- 6 görünümde kafa kapalı ve dikişsiz; yandan ve arkadan maske gibi görünmüyor.
- Yüz bölgesinde (harmanlama bandı hariç) VGGTFace yüzeyine ortalama uzaklık < 0,5 mm.

**02:00 hibrit seçeneği:** 2. adımda boş FLAME yerine Plan A'nın fotoğraflara oturtulmuş tam kafası kullanılır. Bu kafanın arkası siluetle oturtulmuş ve iris ölçeğiyle ölçeklenmiştir. Ayrıntı §8'de.

### 4.4 Kameraları sözleşmeye çevirme (iki aday için aynı)
- **B‑P:** Kameralar `.frame` dosyalarında (`R_base_*`, `t_base_*`, `fl`, `pp`), 512×512 kırpım üzerinde. Yorum için `scripts/viz_head_centric_cameras.py --DO_PROJECTION_TEST` referans alınır.
- **B‑V:** Kameralar §4.5 yama 1 ile `cameras.npz`'ye yazılır. Dışsal matris dünyadan kameraya (OpenCV); içsel matris `SIMPLE_PINHOLE`, 518×518 kare üzerinde; dünya keyfi ölçekli. Kare, bizim baş merkezli kırpımımızdır; kutusu `(x0, y0, kenar)` olarak kaydedilir, ölçek `s = 518 / kenar`.

İki adımlı dönüşüm:
1. **Orijinal çözünürlüğe:** `fx = fx_c / s`, `fy = fy_c / s`, `cx = cx_c / s + x0`, `cy = cy_c / s + y0`. Bu yapılmazsa doku kayar veya bulanık olur ve A2 puanı düşer.
2. **FLAME kanonik uzayına:** Mesh'e uygulanan dönüşüm `X_flame = σ·Q·X + T` ise kamera `R' = R·Qᵀ`, `t' = σ·t − R·Qᵀ·T` olur.

**Yedek yol, kamerayı yeniden kestirmek (`core_b/recover_cameras.py`):** İç kamera parametrelerinin yorumu takılırsa çekirdeğin kamerası hiç kullanılmaz. Son mesh (FLAME topolojisi) ve orijinal görüntüler alınır. Her görüntü için MediaPipe noktaları + FLAME eşlemesiyle `cv2.solvePnP` çözülür (odak EXIF'ten, `ortak_sozlesme.md` baştaki adım 3). Ardından siluetle küçük bir iyileştirme yapılır. Kırpım hesabına hiç girmez; iki aday için de çalışır. Plan A'nın `product/flame_io.py` ve eşleme dosyası kullanılır.

**Doğrulama:** Tek bir kameranın izdüşürdüğü doku fotoğrafla örtüşüyor mu? Plan A'nın `eval/overlay` aracıyla bakılır.

### 4.5 B‑V için zorunlu yamalar (`core_b/patches/`, B2)
1. **Kameraları kaydet:** `vggtface_infer.py` sonunda her görüş için dışsal ve içsel matris ile görüntü adı `cameras.npz` olarak yazılır.
2. **Vertex eşlemesini kaydet:** ağız içi silinmeden önceki indeks listesi (hangi vertex'lerin kaldığı) da yazılır. §4.3'teki barisentrik eşleme buna dayanır.
3. **Hataları yutma:** kişi klasörünü saran `try/except` yalnız ekrana yazıyor. Hata yeniden fırlatılır; yoksa model çıkmadığı hâlde süreç "bitti" görünür.
4. **Boş maske:** maske `mask.max()`'a bölünüyor; maske tamamen sıfırsa NaN çıkar. Sıfıra bölme engellenir, F2 uyarısı üretilir.
5. **Kalıcı süreç (B‑L2):** facer, UV ağı ve VGGT bir kez yüklenir. Ön işleme ve geri çatma aynı Python sürecinde art arda çağrılır. Bu süreç §3.7'deki çekirdek işçisidir.
- Yamalar küçük ve `git diff` olarak saklanır; kurulum betiği bunları otomatik uygular. Lisans MIT olduğu için değişiklik serbest; README'de "değiştirildi" notu düşülür.

---

## 5. Seviyeli teslim ve B iç kararı

| Seviye | Bitiş | İçerik | Kabul testi |
|---|---|---|---|
| **B‑L0** | 20:00 | B‑P, geliştirme setinden 1 kişi (3 foto + varsa ±90°), **Colab A100**; **süre ölçümü**; sözleşme çıktısı | Plan A'nın `eval/overlay` aracıyla bindirme doğru hizalanıyor |
| **B‑V0** | 22:00 | B‑V, aynı kişi, Colab A100; süre + tepe VRAM; tam kafa tamamlamayla (§4.3) sözleşme çıktısı | 6 görünümde kapalı, dikişsiz kafa; bindirme hizalı |
| **B iç kararı** | 00:00 | **Geliştirme setinin tamamı**, iki aday (toplu iş Kaggle'da, süre ölçümü A100'de), §8'deki ölçümlerle karşılaştırılır (alttan görünüm dahil) | Karar ve gerekçe `docs/decisions.md`'de |
| **B‑L1** | 02:00 | Seçilen adayda:<br>• video kareleri girdiye eklenir (**+5**)<br>• ağırlık/parametre ayarı<br>• kameralar orijinal çözünürlükte (§4.4)<br>• ürün katmanına ve tünele bağlanır (§3.7) | Laptop tarayıcısında dokulu, araçları çalışan model |
| **B‑L2** | 07:00 | **Hız**, seçilen adayda:<br>• tek kalıcı çekirdek işçisi (facer, PIPNet/VGGT ve Pixel3DMM ağları bir kez yüklenir)<br>• B‑P: MICA kapalı, `iters` / `global_iters` / `early_stopping_delta` taraması, `COMPILE=True` denemesi<br>• B‑V: görüş sayısı ve demet ayarlaması iterasyonları<br>• süre, tünel dahil laptoptan ölçülür | B‑P: < 3 dk (+10). B‑V: < 1 dk (+20) |

**B iç kararının kuralları (00:00):**
- B‑V ancak **hem** geliştirme setinin tamamında çökmeden çalışıyorsa **hem de** tam kafa tamamlaması kabul testini geçiyorsa seçilebilir.
- Seçilmeyen aday o hâliyle dondurulur ve B'nin yedeği olarak kalır. Üzerinde iş yapılmaz.
- Karar ölçümlerle verilir: süre, sağlamlık, burun siluet IoU, landmark hatası, kör karşılaştırma (§8).

### Görev dağılımı
**B1 (Colab):**
- [ ] 15:30 Colab işlem birimini kontrol et, `VGGT-1B-Commercial` formunu doldur
- [ ] 15:30–18:30 `core_b/setup_cloud.sh` (§3.1–3.3) T4/L4 çalışma zamanında; ortamı Drive'a paketle
- [ ] 18:30 Git/Kalma‑1
- [ ] 18:30–20:00 B‑L0 (geliştirme seti, A100'de süre)
- [ ] 20:00 Git/Kalma‑2 (oturum kopması provası)
- [ ] 20:00–22:00 VGGTFace eklentisi (§3.5), B‑V0
- [ ] 22:00–00:00 Geliştirme seti ölçümleri, 00:00 B iç kararı (B2 ile)
- [ ] 00:00–01:00 B‑L1'e başlangıç; uyku 01:00–03:00 (A100 silinir)
- [ ] 03:00–07:00 B‑L2 hız çalışması (A100)
- [ ] 11:30 test günü hazırlığı (§9), test günü üretimi

**B2 (Kaggle + laptop):**
- [ ] 15:30 Kaggle telefon doğrulaması; Google Drive ağırlıklarını tarayıcıdan indirip Drive'a ve Kaggle özel veri setine yedekle
- [ ] 16:30–18:30 `core_b/p3dmm_to_contract.py` (§4.1), geliştirme setini Drive'a ve Kaggle'a yükle
- [ ] 18:30–20:00 Kaggle'da `setup_cloud.sh` (Git/Kalma‑2'nin Kaggle kısmı)
- [ ] 20:00–22:00 zorunlu yamalar (§4.5), `core_b/complete_head.py` (§4.3), kamera dönüşümü (§4.4); yedek olarak `core_b/recover_cameras.py`
- [ ] 22:00–23:30 `core_b/worker.py`, Colab'da ürün sunucusu + cloudflared tüneli (§3.7) → Git/Kalma‑T
- [ ] 22:00–00:00 Kaggle'da geliştirme setini iki adayla toplu işle
- [ ] 00:00–02:00 B‑L1: `product/frames.py` (iki çekirdek ortak kullanır), ürün katmanına bağlama; 01:00'den sonra B1 uyurken tek başına
- [ ] B‑L2 parametre taraması Kaggle T4'te paralel; uyku 03:00–05:00
- [ ] `docs/benchmark.md`: aşama başına süre ve tepe VRAM (A100 / L4 / T4), tünel süresi ayrı satırda
- [ ] 07:00 sonrası README lisans tablosu

---

## 6. Pivot kuralları

| Durum | Karar |
|---|---|
| 18:30'da Colab'da B‑P örneği çalışmıyor | 20:00'ye kadar ek süre. Yine olmazsa **B ekibi Plan A'ya katılır** (VGGT/L2, ek araçlar, sunum, değerlendirme) |
| Colab'da çalışıyor, Kaggle'da çalışmıyor | Kaggle yalnız ağ tahmini ve toplu işler için denenir; olmazsa bırakılır. Toplu işler Colab'da L4/T4 ile sırayla yapılır |
| B‑P'nin oturtma adımı (`track.py`) çalışmıyor ama ağ tahminleri çalışıyor | B‑V'ye geçilir; VGGTFace Pixel3DMM'den yalnız UV ağını kullanır |
| B‑V 22:00'de çalışmıyor (kurulum veya hata) | B‑V bırakılır, B‑P ile devam. B2'nin tam kafa kodu 02:00 hibriti için saklanır |
| B‑V T4'te 16 GB'a sığmıyor | fp16, kırpma, 16 → 12 → 8 görüş. Olmazsa B‑V yalnız A100'de çalışır; Kişi 2/3 için T4'te B‑P kullanılır |
| Tam kafa tamamlama dikişli veya bozuk | Harmanlama bandı genişletilir. 00:00'a kadar düzelmezse B‑V seçilmez |
| Tünel (cloudflared) çalışmıyor | Colab port vekili → defter akışı (§3.7). Hiçbiri 02:00'ye kadar oturmazsa B Kişi 1'e aday olamaz; Kişi 3 için defter akışıyla kullanılır |
| Colab işlem birimi azalıyor | Hız taraması Kaggle'a kayar; A100 yalnız 07:00 ölçümü ve test günü için kalır (§2) |
| Test günü A100 verilmiyor | L4, sonra T4 (Colab veya Kaggle). Süre > 10 dk ise Kişi 1'i Plan A üretir |
| Test günü internet kesik veya yavaş | Telefon paylaşımı. O da olmazsa üç kişiyi Plan A iki 3070'te üretir (Kişi 3, Kişi 1 bittikten sonra 3070 #1'de) |
| Seçilen aday çalışıyor ama > 10 dk | Yalnız **ağ tahminleri** (normal + UV haritası) kullanılır, Plan A'nın hızlı optimizasyonuna ek kayıp olarak verilir (hibrit) |
| 3–10 dk arası | Kişi 2/3 için ideal hat (10 dk sınırı, kalite ≥ 2/4 yeter) |
| < 3 dk ve kalite A'dan iyi | Kişi 1 adayı (karar §8) |

---

## 7. Ortak çıktı sözleşmesi (Plan A ile tek ortak nokta)

Plan B yalnızca **çekirdeği** üretir. Doku, burun araçları, arayüz, dışa aktarma, girdi düzeltme ve video kare seçimi ("ürün katmanı") ortak koddur; çoğunu Plan A ekibi yazar, `product/frames.py`'yi B2 yazar. Plan B çıktısı bu katmana takılır (`--core b-p` veya `--core b-v`). Bu yüzden B ekibi arayüz yazmaz; bütün emeği modelin doğruluğuna ve hızına gider.

Bir kişi için klasörler:

```
out/<kisi_id>/inputs/          (ÜRÜN KATMANI yazar, çekirdekler okur)
  00_on.png, 01_sag45.png, 02_sol45.png, [03_sag90.png, 04_sol90.png], [10_f00.png …]
                  EXIF yönü düzeltilmiş PNG'ler; ad sırası = görüş sırası (VGGTFace'in metin sıralamasıyla uyumlu)
  inputs.json     her görüntü için: orijinal dosya adı, W, H, kind, MediaPipe yaw, EXIF f35 (varsa)
out/<kisi_id>/core/            (ÇEKİRDEK yazar)
  mesh.npz        verts: (5023,3) float32 — FLAME kanonik uzayı (y yukarı, z öne), METRE
                  faces: (9976,3) int32 — FLAME şablonuyla aynı
  cameras.json    her girdi görüntüsü için:
                  { "image": "00_on.png", "width": W, "height": H,  # inputs/ görüntüsünün TAM çözünürlüğü (kırpım değil!)
                    "K": [[fx,0,cx],[0,fy,cy],[0,0,1]],             # piksel cinsinden
                    "R": 3x3, "t": [3],                              # dünya→kamera (OpenCV: x sağ, y aşağı, z ileri)
                    "kind": "front|right45|left45|right90|left90|video" }
  meta.json       { "core": "A|B-P|B-V|H", "version": "...", "timings_s": {...},
                    "scale_source": "iris|model", "warnings": [...] }
```

- **B‑V:** §4.3'teki tamamlamadan sonra FLAME topolojisindedir; sözleşmeye aynen uyar.
- **İlk saat doğrulaması (B1 + A1):** Pixel3DMM'in `FLAME2023_no_jaw` modeli ile Plan A'nın `FLAME 2023 Open` modeli **aynı 5023 vertex topolojisinde mi?** Farklıysa B‑P çıktısı en yakın nokta eşlemesiyle aktarılır (1 saatlik iş).
- **Metrik ölçek:** FLAME yaklaşık metre biriminde çalışır. mm araçlarının doğruluğu için ürün katmanındaki iris ölçeği (`product/scale.py`) B çıktısına da uygulanır.
- **Burun araçları ve anatomik noktalar** FLAME şablonunda bir kez tanımlanır (`ortak_sozlesme.md` §5.1). Sözleşmeye uyan her çekirdek bunları değişiklik yapmadan kullanır.
- **Repo:** Tek GitHub reposu. Plan B'nin dalı `core-b`. Colab ve Kaggle repoyu `git clone` ile çeker. **`.gitignore`'da `data/`, `out/`, görüntü/video uzantıları, `third_party/` ve ağırlıklar bulunmalı** (tam liste `ortak_sozlesme.md` §5). Yüz fotoğrafları, FLAME dosyaları ve ağırlıklar asla repoya girmez.

---

## 8. Karşılaştırma ve karar protokolü (iki planda aynı)

**Girdiler:** Geliştirme setindeki **tüm** gönüllüler + 4 takım üyesi. İki çekirdek aynı fotoğraflarla çalıştırılır; Plan A 3070'te, Plan B **Colab A100'de** (süre tünel dahil, test laptopundan ölçülür). Ürün katmanı ortak olduğu için fark yalnız çekirdekten gelir. Plan B'yi 07:00'de, 00:00'daki iç kararla seçilen aday (B‑P veya B‑V) temsil eder.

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
- **Bulut riski eşitlik bozucudur:** puanlar eşit veya fark ≤ 3 ise Plan A (yerel, internetsiz) seçilir.
- Örnek: B, A'dan 3 benzerlik puanı iyi ama 2,5 dk sürüyorsa (+10) ve A <1 dk ise (+20), **A seçilir**. Bu yüzden B‑L2'deki hız çalışması kazanma şansı için kritik.

**Kaybeden çekirdeğin rolü:** Kişi 2/3 üretimi (+5 / kişi), Kişi 1 için sıcak yedek.

**Hibrit (zaman kalırsa, 02:00 ara kıyasında karar verilir):**
- **(a)** Pixel3DMM'in normal/UV tahminleri Plan A optimizasyonuna ek kayıp olarak verilir. Bu durumda Plan A'nın çekirdeği de Colab'da çalışır (ağ tahminleri orada).
- **(b)** Plan A'nın tam kafası + VGGTFace'in yüzü (§4.3'teki tamamlama, A'nın kafasıyla). Ancak 02:00'de **hem A hem B‑V** çalışıyorsa denenir. Colab'da çalışır; A'nın kodu saf PyTorch olduğu için Colab'ın kendi Python'una kurulur. `meta.json` içinde `"core": "H"` olarak işaretlenir ve 07:00'de üçüncü aday olarak aynı ölçümlere girer.

---

## 9. Zaman çizelgesi (Plan B)

| Saat | B1 (Colab) | B2 (Kaggle + laptop) | Kontrol |
|---|---|---|---|
| 15:30–18:30 | Kurulum betiği (T4/L4), ortam paketi | Kaggle doğrulama, ağırlık yedekleme, VGGT formu, `p3dmm_to_contract.py` | 16:30 takım çekimi (§10) |
| 18:30 | | | **Git/Kalma‑1 (Colab, B‑P)** |
| 18:30–20:00 | B‑L0 (geliştirme seti, A100) | Kaggle kurulumu | |
| 20:00 | | | **Git/Kalma‑2 (oturum kopması + Kaggle)** |
| 20:00–22:00 | VGGTFace, B‑V0 | Yamalar, tam kafa tamamlama, kamera dönüşümü | 21:00 **Kontrol‑1:** sözleşme formatında mesh (B‑P) |
| 22:00 | | | **Git/Kalma‑V (Colab, B‑V)** |
| 22:00–00:00 | Geliştirme seti ölçümleri | Çekirdek işçisi + tünel; Kaggle'da toplu iş | 23:30 **Git/Kalma‑T (test yolu)** |
| 00:00 | | | **B iç kararı:** B‑P mi B‑V mi |
| 00:00–02:00 | B‑L1 (01:00'e kadar, sonra uyku) | B‑L1: video kareleri, ürün katmanına bağlama | |
| 02:00 | | | **Kontrol‑2:** ara kıyas + hibrit kararı + kalan Colab birimi |
| 02:00–07:00 | B‑L2 (A100'de hız, 03:00'ten sonra) | Parametre taraması (Kaggle); uyku 03:00–05:00 | |
| 07:00 | | | **NİHAİ KARAR** |
| 07:00–10:30 | Kaybedense: Kişi 3 hattını sağlamlaştır | README lisans tablosu (⚠️ NC işaretleri), sunum katkısı | |
| 10:30–11:30 | | | **Tam prova:** OBS + saniyeli saat, üç makine paralel. Plan B için salon interneti **ve** telefon paylaşımıyla ayrı ayrı |
| 11:30 | A100 al, ortamı Drive'dan aç, işçiyi başlat ve ısıt (bir kişi uçtan uca), tünel adresini test laptopuna yaz | Kaggle T4'te aynı hazırlık (yedek) | Sekmeler açık kalır |
| 12:00 | | | Sürüm etiketi; **12:30 kod dondurma** (`v1.0-freeze`) |
| 12:30–13:00 | **B kazanırsa:** Kişi 1 → Colab A100 (B); Kişi 2 ve 3 → iki 3070 (A). **A kazanırsa:** Kişi 1 ve 2 → iki 3070 (A); Kişi 3 → Colab A100 (B), yedeği Kaggle T4 | — | Her laptop kendi saatli ekran kaydı; 13:00'e kadar yükleme |

---

## 10. Veri (herkes, 16:30 civarı)

- **Model eğitimi yok, eğitim veri seti gerekmez.** İki aday da önceden eğitilmiş ağırlıkları kullanır ve her kişi için yalnız oturtma (optimizasyon) yapar. Veri yalnız **doğrulama ve karar** için gerekir.
- **Kurulum testi verisi:** Pixel3DMM reposundaki `media/example_multi_images` (18:30 kapısı). Gönüllü verisi gerekmez.
- **Geliştirme seti** (etkinlik açılışında verilir; ana doğrulama seti): Drive'daki özel `hack/data/` klasörüne ve Kaggle'da özel bir veri setine yüklenir. Repoya girmez. Etkinlik sonunda Drive'dan (çöp kutusu dahil), Kaggle'dan ve Colab oturumlarından silinir.
- **Takım çekimi** (raporun §4.1 protokolü): 4 kişi × (ön, sağ 45°, sol 45°, sağ 90°, sol 90°, 5–10 sn baş çevirme videosu). İyi ve eşit ışık, nötr ifade, alın açık, gözlüksüz.
  - **Kumpas veya cetvel ölçümü:** kanat tabanı genişliği, burun uzunluğu (nazion–uç), burun ucu çıkıklığı (yaklaşık) → `olcum.json`. mm hatası için tek gerçek ölçü kaynağı bu.
- **Kamuya açık veri setleri** (H3DS, NeRSemble, REALY, NoW, FaceScape, Ava‑256): hepsi kayıt veya başvuru istiyor, onay genelde 1 gün veya daha uzun. 24 saatte **plana konmaz**; zaten açık hesabı olan biri varsa yalnız ek kontrol olarak kullanılır.
- **Sağ/sol tanımı:** Rapor "Sağ çapraz: baş sağa yaklaşık 45° dönük" diyor; kimin sağı olduğu yazmıyor. Tek tanım `docs/decisions.md`'ye yazılır (Plan A ile ortak) ve geliştirme setinde bir kişinin fotoğraflarına bakılarak doğrulanır.
- Klasör yapısı: `data/<kisi_id>/{on,sag45,sol45,sag90,sol90}.jpg`, `video.mp4`, `olcum.json`

---

## 11. Rapora uygunluk (Plan B'nin sorumlu olduğu maddeler)

| Rapor maddesi | Plan B'deki karşılığı |
|---|---|
| F3 kişiye özgü kafa, **ortalama burun değil** | B‑P: piksel başı UV/normal ipuçlarıyla oturtma, `ignore_mica=True` (ortalama kimlik önseli kapalı). B‑V: VGGT nokta haritası + UV ile demet ayarlaması |
| A5 bütünlük (tam kafa, yandan yassı değil) | B‑P doğal olarak tam kafa. B‑V: zorunlu tam kafa tamamlama (§4.3); geçmezse B‑V seçilmez |
| A4 alt görünüm (burun delikleri) | B‑V: burun deliği koruma (§4.3 adım 4); 00:00 kararında alttan görünüm ayrıca karşılaştırılır |
| F4 fotoğraftan doku | Kameralar orijinal çözünürlüğe dönüştürülür (§4.4) → ortak `texture_bake.py` keskin doku üretir |
| F13 video (+5) | Video kareleri girdiye eklenir (B‑L1). B‑V'de ilk 16 görüşün içinde |
| Kişi 1 ≤ 10 dk (kırmızı çizgi) | Her çalıştırmada zaman aşımı; > 10 dk ise Kişi 1'e verilmez |
| Kişi 2 ve 3 (+10) | Kaybedersek Kişi 3 bulutta; Kaggle T4 yedek |
| Lisans beyanı (zorunlu) | Tüm NC bileşenler README'de ⚠️ ile işaretlenir |
| Donanım beyanı (zorunlu) | "Colab Pro A100 (Plan B üretimi), Kaggle T4 (toplu değerlendirme ve yedek), RTX 3070 laptop ×2 (Plan A)" |
| KVKK beyanı | Puanlama rehberindeki D maddesi "fotoğrafların paylaşılmadığı, **internete yüklenmediği** ve silineceği" beyanını arıyor. Plan B fotoğrafları buluta yüklediği için beyan **doğru** yazılır: "Fotoğraflar yalnız takımın özel Colab/Kaggle oturumlarında işlendi, kimseyle paylaşılmadı, kalıcı olarak saklanmadı ve etkinlik sonunda silindi." Bu maddeden puan kaybı olabilir; B Kişi 1'i üretirse sunumda açıkça söylenir |

---

## 12. Hemen şimdi

1. **B1:** Colab işlem birimini kontrol et, T4 çalışma zamanında micromamba ortamını kurmaya başla (§3.1). `VGGT-1B-Commercial` başvuru formunu doldur.
2. **B2:** Kaggle hesabını telefonla doğrula. Pixel3DMM'in Google Drive ağırlıklarını tarayıcıdan indirip Drive'daki `hack/weights/` klasörüne ve Kaggle özel veri setine yedekle.
3. **A1'den al:** FLAME 2023 + FLAME 2020 (B‑P için), FLAME 2023 Open + `FLAME_masks.pkl` (B‑V tamamlaması için). Drive'daki özel klasöre konur. VGGT ağırlığı doğrudan Colab'a indirilir.
4. **16:30:** 20 dakikalık takım çekimi ve kumpas ölçümü (Plan A ekibiyle birlikte).

### 12.1 Kuruluma başlamadan önce hazır olması gerekenler

| # | Ne | Kim | Neden |
|---|---|---|---|
| 1 | Colab Pro aktif, A100 seçilebiliyor; **kalan işlem birimi** not edildi | B1 | A100 bütçesi bütün planı belirler (§2) |
| 2 | Google Drive'da ~30 GB boş yer | B1 | Ortam paketi (~10–15 GB), ağırlıklar (VGGT ~5 GB), veri |
| 3 | Kaggle hesabı **telefonla doğrulanmış** | B2 | Doğrulanmamış hesapta GPU ve internet açılamıyor |
| 4 | FLAME dosyaları A1'den (Drive'a özel olarak) | A1 → B | Aynı dosyalar iki kez indirilmez |
| 5 | `VGGT-1B-Commercial` başvurusu gönderildi | B1 | Onay gelmezse NC ağırlıkla devam edilir, README'de işaretlenir |
| 6 | Test laptopunda Colab'ın Google hesabı açık; telefon paylaşımı (hotspot) çalışıyor | B1 | Port vekili yedeği ve internet yedeği (§3.7, §6) |
| 7 | Salonun internetinin hızı ölçüldü (yükleme/indirme) | B2 | Tünel süresini belirler |

1–3 olmadan Plan B başlayamaz. Colab Pro yoksa veya birim çok azsa A100 yerine L4/T4 ile devam edilir ve hız beklentisi +5'e düşürülür.
