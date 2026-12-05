# Üç Planın Karşılaştırması ve Puanlaması

> Hazırlanma: 5 Aralık 2026 · Karşılaştırılan belgeler:
> - **Plan A:** `plan_a_flame_fit.md`: kendi FLAME oturtmamız (iki 3070, Windows)
> - **Plan B:** `plan_b_pixel3dmm.md`: Pixel3DMM çoklu fotoğraf modu (5050 + Colab + Kaggle)
> - **Plan C:** `Hackathon_3D_Burun_Uygulama_Rehberi.md` (takım arkadaşının rehberi): VGGT + Pixel3DMM UV + VGGTFace (Colab + Kaggle + 5050)
>
> **Önemli:** Buradaki puanlar ölçüm değil, **uzman tahmini**. Kaynaklar: üç belge, yarışma raporu, repoların kodu ve README'leri, VGGTFace makalesindeki ölçümler. Gerçek karar, planlarda tanımlanan 07:00 ölçümüyle verilmeli.

> **Güncelleme (5 Aralık): §5'teki öneriler uygulandı.**
> - **Plan C, Plan B'ye katıldı.** `plan_b_pixel3dmm.md` artık iki aday içeriyor: B‑P (Pixel3DMM) ve B‑V (VGGTFace). VGGTFace eklentisi §3.5'te, zorunlu tam kafa tamamlama §4.3'te. B ekibi 00:00'da iç kararla adayını seçiyor. KVKK düzeltmesi (§2) ve 23:30 zaman kutusu (§3.6) da eklendi.
> - **Plan C'nin mühendislik pratikleri Plan A'ya eklendi** (`plan_a_flame_fit.md` §5.1, §5.2, §7.1). Burun ucu kalkıklığının pivot hatası orada düzeltildi.
> - **Birleşik Plan B için yeni tahmin:** çalışırsa ~102–115 (B‑V ve tam kafa tamamlaması da çalışırsa üst uç). Yerelde çalışma olasılığı hâlâ B‑P'ye bağlı (~%55–70). Risk ayarlı beklenti ~70–76. Plan A ana plan olarak kalıyor (~99).
> - Aşağıdaki tablolar birleşmeden önceki üç ayrı planı değerlendiriyor.

> **Güncelleme 2 (5 Aralık): Plan B'nin donanımı ve KVKK kuralı değişti.**
> - Plan B artık yalnız **Colab A100 + Kaggle T4** kullanıyor; 5050 yok. Aşağıdaki tablolarda geçen "5050", "sm_120", "cu128" ve "WSL" riskleri artık geçerli değil. A100 ve T4, Pixel3DMM README'sinin kendi CUDA 11.8 yolunda.
> - Takım kararıyla **KVKK kısıtı kaldırıldı**: geliştirme seti Colab ve Kaggle'da işlenebilir. Plan C'nin "KVKK açığı" maddesi ve "KVKK uyumu" satırı bu karara göre artık eleme nedeni değil. Ama puanlama rehberindeki D maddesi "internete yüklenmediği" beyanını arıyor; beyan doğru yazılmalı ve bu maddeden puan kaybı olabilir (Plan B §11).
> - **Yeni riskler:** Colab işlem birimi (A100 ~11–15 birim/saat), A100'ün verilmemesi, oturum kopması, test günü internet ve tünel. Önlemler Plan B §2, §3.7 ve §6'da.
> - **Yeni tahmin:** B‑P'nin zamanında çalışma olasılığı ~%55–70'ten **~%75–80**'e çıkıyor (derleme riski kalktı). Test günü bulut ve internet riskiyle Kişi 1'i B'nin üretme olasılığı ~%65–70. Risk ayarlı beklenti ~78–85. Plan A ana plan olarak kalıyor (~99); eşitlikte bulut riski yüzünden A seçiliyor.

---

## 1. Kısa sonuç

| | **Plan A** FLAME‑Fit | **Plan B** Pixel3DMM | **Plan C** VGGTFace (arkadaşın rehberi) |
|---|---|---|---|
| Çalışırsa beklenen yarışma puanı (/135) | **~116** | ~102 | ~110 (yazıldığı hâliyle) · ~116 (tam kafa eklenirse) |
| Zamanında **yerelde** çalışma olasılığı | **~%85** | ~%55 (5050), ~%70 (3070 yedeğiyle) | ~%40 |
| Riske göre ayarlanmış beklenti | **~99** | ~66–71 | ~44–46 |
| Nitel puan (/100, §4) | **85** | 61 | 58 |
| En güçlü yanı | Hız, sağlamlık, mm doğruluğu, lisans | Hazır, yüksek doğruluklu yüz oturtma | **En yüksek yüz doğruluğu** + en iyi mühendislik belgesi |
| En büyük zaafı | Doğruluk tavanı bizim koda bağlı | Hız (birkaç dakika) ve 5050 kurulumu | **Yalnız yüz maskesi üretir**, en uzun kurulum zinciri, **KVKK açığı** |

**Öneri:**
1. **Plan A ana plan olarak kalsın.** Riske göre ayarlanmış beklentisi açık ara en yüksek.
2. **Plan C ayrı bir ekip planı olmasın, Plan B'nin içine katılsın.** VGGTFace'in ilk kurulum adımı zaten Pixel3DMM'i kurmak. B ekibi Pixel3DMM'i kurduğunda VGGTFace'e geçiş birkaç saatlik ek iş. B ekibi iki yöntemi de aynı ortamda dener ve iyi olanı çıkarır.
3. **Plan C'nin iyi mühendislik pratikleri Plan A'ya alınsın** (§5.1). Belge bu açıdan üç planın en iyisi.

---

## 2. Plan C'nin (arkadaşın rehberi) ayrıntılı değerlendirmesi

### 2.1 Güçlü yanları (gerçekten iyi)
- **Belge kalitesi çok yüksek.** Her aşamada amaç, AI'ya verilecek görev, kabul kriteri ve yedek plan tanımlı. Kapı (gate) yapısı, `git tag` disiplini, karar günlüğü ve "Hiçbir şey test edilmedi" dürüstlük notu var.
- **Araçlar veriyle tanımlanmış.** `tools.json` şeması, araç türleri (öteleme, simetrik toplam genişlik, dönme, yüzde) ve **mm testleri** ("kaydırıcı X → ölçülen Δ ≈ X, tolerans %1") var. Jürinin 5. sorusuna en doğrudan kanıt bu.
- **Vertex picker aracı** ve **jeodezik mesafe + smoothstep bölge ağırlıkları:** burun noktaları elle uydurulmuyor, araçla bir kez seçiliyor.
- **Geometri doğruluğu kanıtlı.** VGGTFace makalesinde (AAAI 2026) H3DS ölçütünde ortalama **1,18 mm** hata var. Aynı tabloda Pixel3DMM 1,69 mm, çok görüşlü HRN 1,46 mm. RTX 4090'da 16 görüşle **< 10 sn**.
- Doğru kararlar: Skullptor ve 2D difüzyon dışarıda; doku yalnız fotoğraftan, üretken model yok; FLAME 2023 Open; testte internetsiz çalışma; kütüphanelerin yerel paketlenmesi.

### 2.2 Zayıf yanları ve rapora aykırılıklar

| # | Sorun | Neden önemli | Kanıt |
|---|---|---|---|
| 1 | **VGGTFace yalnız yüz bölgesini üretir; tam kafa üretmez** | Rapor ve ses kaydı uyarısı: "kafa sağa sola döndüğünde yassı kalmayacak, tam 3D olacak" (A5). Kafa arkası, saç ve boyun yoksa model yandan ve arkadan **maske gibi** görünür; A1 ve A5 düşer. Rehberde bunun için bir adım yok. | Kod: kullanılan şablon `assets/flame_template.ply`, 1372 vertex'lik bir yüz parçası (tam FLAME 5023); bir kez alt bölünüyor. Makale: "The facial region is subdivided to approximately 5000 vertices." |
| 2 | **Burun deliği ayrıntısı belirsiz** | Alt görünümde (A4, kanat tabanı ve delikler arası köprü araçları) burun deliği ayrıntısı kaybolabilir. Rehber bunu "[DOĞRULA — bilinmiyor]" diye bırakmış. İlk çıktıda alttan bakılacak. | İlk incelemede koddaki `flame_cut_fill_nose.ply` adı görüldü. 5 Aralık doğrulaması: bu ad koşulmayan bir kod dalında; asıl şablon `flame_template.ply` |
| 3 | **KVKK açığı** | Rehber Kaggle'ı "dev setini toplu işleme" için, Colab'ı da **canlı test makinesi seçeneği** olarak öneriyor. 5050 derlemesi 2 saatte olmazsa "arka ucu Colab'da çalıştır" diyor. Rapor gönüllü verisinin internete yüklenmesini yasaklıyor. Bu yol hem kural ihlali hem de sunumdaki KVKK beyanını yanlış yapar. | Rehber §3, §6.3, §15.5 |
| 4 | **Olgunluk düşük** ("denenmiş olmalı" şartı) | Repo: 25 yıldız, 3 fork, tek geliştirici, 14 commit, `requirements.txt` yok. Yazar "demo bazı bileşenleri her çalıştırmada yeniden yüklüyor, yavaş olabilir" diyor ve yeni projesi UVFaceFusion'a yönlendiriyor. Makale 1 yıllık ama topluluk kullanımı az. | GitHub sayfası, README |
| 5 | **En uzun kurulum zinciri** | Pixel3DMM (pytorch3d + nvdiffrast derleme) + VGGT + pyfacer + **pycolmap** (bundle adjustment) + **largesteps** (cholespy) + open3d. 5050'de (sm_120) her biri ayrı risk. Rehber de bunu "yüksek/yüksek" risk olarak işaretlemiş. | `vggtface_infer.py` ve `reconstruct_mesh_utils.py` import'ları |
| 6 | **Mutlak mm "çıkmaz" varsayımı** | Ölçek FLAME ortalamasına normalize ediliyor. Plan A'daki iris kalibrasyonu (11,7 ± 0,5 mm) gerçek ölçeğe ~%4–5 hatayla yaklaşır. Jüri sorusu 5'e daha zayıf cevap. | Rehber §8.2 |
| 7 | **Burun ucu kalkıklığı dönme ekseni rinionda** | Uç rotasyonu anatomik olarak kanat‑yüz birleşimi ve subnazal civarında döner. Rinion etrafında döndürmek bütün alt burnu hareket ettirir ve sırtta kırılma oluşturabilir. | `tools.json` → `tip_rotation.pivot_anchor: "rhinion"` |
| 8 | Elimizdeki iki 3070'i kullanmıyor | Yalnız Colab, Kaggle ve 5050 için yazılmış. Bizim donanım dağılımımızda 5050 tek yerel GPU. | Rehber §3 |

### 2.3 Hız gerçeği (Plan B için de yeni bilgi)
VGGTFace makalesindeki tablo, Pixel3DMM'in **tek fotoğraf** oturtmasının RTX 4090'da bile **~70 sn** sürdüğünü gösteriyor. Plan B'nin çoklu fotoğraf modu 5050 laptopta (4090'dan çok daha yavaş, 8 GB) **büyük olasılıkla birkaç dakika** sürer. Bu yüzden Plan B'nin hız bonusu beklentisi **+5 / +10**, +20 değil.
Plan C ise 4090'da 16 görüşte < 10 sn. 5050'de 8 GB'a sığarsa < 1 dk mümkün, ama VGGT'nin 16 görüşteki bellek kullanımı ölçülmeli.

---

## 3. Yarışma puanı tahmini (kategori bazında, plan çalışırsa)

Benzerlik maddeleri 0–4, madde başı × 2 puan. B ve C kategorilerinde Plan A ve B ortak ürün katmanını, Plan C ise kendi tanımladığı arayüzü kullanıyor.

| Kategori (tavan) | Plan A | Plan B | Plan C (yazıldığı gibi) | Plan C + tam kafa |
|---|---|---|---|---|
| A1 Tanınırlık (8) | 6 | 6 | 5 | 7 |
| A2 Doku (8) | 6 | 6 | 6 | 6 |
| A3 Burun profil (8) | 6 | 7 | 7 | 7 |
| A4 Burun ön/alt (8) | 5 | 6 | 6 | 6 |
| A5 Bütünlük (8) | 7 | 6 | 3 | 6 |
| **A toplam (40)** | **30** | **31** | **27** | **32** |
| B Araçlar (30) | 25 | 25 | 24 | 24 |
| C Arayüz (20) | 17 | 17 | 17 | 17 |
| D Sunum (10) | 9 | 7 | 7 | 7 |
| Hız bonusu (20) | 20 | 5–10 | 20 (yerelde) | 20 |
| Video (5) | 5 | 5 | 5 | 5 |
| Kişi 2 + 3 (10) | 10 | 10 | 10 | 10 |
| **Toplam (135)** | **~116** | **~100–105** | **~110** | **~115** |

Gerekçeler:
- **A3/A4:** B ve C piksel başına öğrenilmiş ipuçları kullandığı için yüz ve burun yüzeyinde daha doğru. A'nın burun inceltmesi siluet ve profil konturuna dayanıyor; bu profilde güçlü (A3), önde ve altta daha zayıf (A4).
- **A5:** A ve B tam FLAME kafası üretir. B'de "kafa tepesi aşırı yüksek" issue'su (#17) var. C yazıldığı hâliyle yüz maskesi.
- **D:** A'nın lisansları temiz, mm'yi iris ile gerçek ölçeğe bağlıyor. B ve C'nin zinciri büyük ölçüde ticari olmayan lisanslı; C'de ayrıca KVKK beyanı riski var.
- **Hız:** A'da modeller önceden yüklü saf PyTorch (tahmini 10–25 sn). B'de Pixel3DMM tek fotoğrafta bile 4090'da ~70 sn. C'de 4090'da 16 görüş < 10 sn.

---

## 4. Nitel puanlama (her ölçüt 1–10, toplam /100)

| Ölçüt | Plan A | Plan B | Plan C | Açıklama |
|---|---|---|---|---|
| Model olgunluğu ("denenmiş") | 9 | 7 | 4 | A: MediaPipe, FLAME, BiSeNet, VGGT yıllardır yaygın. B: 547 yıldız, 1,5 yıl. C: 25 yıldız, tek geliştirici |
| Rapora uygunluk | 9 | 8 | 6 | C: tam kafa yok (A5); dolu burun delikleri (A4) |
| KVKK uyumu | 10 | 9 | 4 | C: geliştirme setini Kaggle'da işlemeyi ve testi Colab'da yapmayı seçenek sayıyor |
| Donanım uyumu | 9 | 5 | 5 | A iki 3070'te doğrudan; B ve C 5050'de sm_120 derlemesine bağlı |
| Kurulum güvenliği (yüksek = düşük risk) | 8 | 4 | 3 | C: en uzun zincir (pycolmap, largesteps, pytorch3d, nvdiffrast, pyfacer) |
| Yüz geometrisi doğruluğu | 6 | 7 | 9 | H3DS: VGGTFace 1,18 mm, Pixel3DMM 1,69 mm (tek görüntü); A ölçülmedi |
| Hız potansiyeli | 9 | 4 | 8 | §2.3 |
| mm doğrulama gücü | 9 | 6 | 7 | A: iris ile gerçek ölçek + testler; C: mm testleri çok iyi ama mutlak ölçek yok |
| Belge ve mühendislik kalitesi | 8 | 7 | 9 | C: kapılar, kabul kriterleri, tools.json, testler, prompt kütüphanesi |
| Lisans temizliği | 8 | 4 | 5 | B ve C: Pixel3DMM, FLAME 2020/2023, nvdiffrast ticari değil |
| **Toplam** | **85** | **61** | **58** | |

---

## 5. Ne yapmalı?

### 5.1 Plan C'den Plan A'ya alınacak iyi pratikler (hemen)
1. **`tools.json`:** araç tanımları koddan ayrı, veriyle; arayüz kaydırıcıları buradan otomatik üretilir.
2. **mm/derece birim testleri:** her araç için "kaydırıcı ±X → ölçülen Δ ≈ X (%1)", simetri testi, uç değerlerde NaN ve ters üçgen yok testi.
3. **`vertex_picker.html`:** anatomik noktalar uydurulmaz, araçla bir kez seçilip `anchors.json`'a yazılır.
4. **Jeodezik + smoothstep bölge ağırlıkları:** birincil yöntem; basit, hızlı ve test edilebilir. Basamak oluşmasını önler. Biharmonik ağırlıklara yalnız testlerde basamak görülürse geçilir.
5. **`PROJECT_CONTEXT.md` + `docs/decisions.md`:** AI bağlamı ve karar günlüğü.
6. **Kapı başına `git tag`**, `run_test_person` tek komut betiği, internetsiz çalışma testi, ön yüz kütüphanelerinin yerel paketlenmesi.

### 5.2 Plan C'nin Plan B'ye katılması (önerilen birleşme)
- **B ekibi tek ortam kurar:** Pixel3DMM kurulumu hem B hem C için zorunlu ilk adım. Üstüne VGGT ağırlığı, pyfacer, pycolmap ve largesteps eklenir.
- **İki yöntem aynı geliştirme setinde, 5050'de denenir:** Pixel3DMM çoklu fotoğraf (B) ve VGGTFace (C). İyi olan B ekibinin adayı olur.
- **C için zorunlu ek iş, "tam kafa tamamlama":** VGGTFace yüz mesh'i FLAME UV düzeniyle uyumlu. Plan A'nın tam FLAME kafası bu yüze oturtulur ve yüz bölgesi VGGTFace ile değiştirilir; sınır yumuşak harmanlanır. Bu sayede A5 sorunu çözülür.
- **C'nin KVKK düzeltmesi:** geliştirme seti ve test **yalnız 5050'de**. Kaggle ve Colab yalnız takım fotoğraflarıyla.
- **C'nin araç düzeltmesi:** uç rotasyonunun ekseni rinion değil, kanat‑yüz birleşimi ve subnazal civarı.

### 5.3 En yüksek tavan: hibrit (yalnız 02:00 ara kıyasında iki taraf da çalışıyorsa)
**Plan A'nın tam kafası + hızı + iris ölçeği** ile **VGGTFace'in yüz doğruluğu** birleşir. Tahmini tavan ~120+. Yerelde < 1 dk'yı koruyabilmek için VGGTFace'in 5050'de veya 3070'te süresi ölçülmüş olmalı.

### 5.4 Plan B için düzeltme
Hız beklentisi **+5 / +10** olarak güncellenmeli (Pixel3DMM tek görüntüde 4090'da ~70 sn). 5050'de ilk ölçüm 20:30 kontrolünde alınmalı. 10 dakikaya yaklaşıyorsa yalnız Kişi 2/3 hattı olarak kullanılmalı.

---

## Kaynaklar
- VGGTFace: [GitHub](https://github.com/grignarder/vggtface) · [arXiv 2511.20366](https://arxiv.org/abs/2511.20366) (Tablo 1: H3DS/NeRSemble mm hataları ve süreler; Uygulama Ayrıntıları: "facial region … approximately 5000 vertices")
- Pixel3DMM: [GitHub](https://github.com/SimonGiebenhain/pixel3dmm)
- Kod incelemesi: `vggtface_infer.py` (şablon `assets/flame_template.ply`, 1372 vertex; pycolmap BA; ilk 16 görüş; kamera kaydetmiyor; girdiyi `.png` bekliyor), `reconstruct_mesh_utils.py` (largesteps, pytorch3d knn, open3d)
