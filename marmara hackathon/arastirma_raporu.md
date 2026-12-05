# Fotoğraftan 3D Burun Simülasyonu — Kazanma Araştırması

> Marmara Yapay Zekâ Hackathonu · Pro Sicht konusu · 4 kişilik takım
> Kaynaklar: yarışma raporu (13 sayfa), `hackathon_puanlama_rehberi.md`, sponsor sunumu (7 slayt), web taraması (Aralık 2026).
> Bu belge yalnızca araştırmadır; kodlamaya takımın onayıyla geçilecek.

---

## 0. Tek paragrafta öneri

**Üretici (generative) model kullanmayın, "ölçerek oturtun".** Fotoğraflardan kişinin yüzünü uyduran tek görüntülü ya da üretici modeller burnu ortalamaya çeker veya ayrıntı uydurur. Rapor da bunu açıkça uyarıyor (s.9). Kazandıracak yol şu: **FLAME 2023 Open** kafa şablonu (sabit topoloji, CC‑BY‑4.0) birkaç görüntüye **optimizasyonla oturtulur**. Burun ayrıca **profil ve çapraz fotoğraflardaki burun dış çizgisine** ve **VGGT/MapAnything nokta bulutuna** göre vertex bazında inceltilir. Ölçek **iris çapıyla (11,7 mm)** metrik yapılır. Doku, fotoğraflar UV haritasına **izdüşürülüp çok bantlı (Laplacian) harmanlanarak** çıkarılır. Burun araçları her kişi için bir kez hesaplanan **morph target**'lar olarak GLB içine gömülür; kaydırıcı tarayıcıda anında çalışır. Bütün hat saf PyTorch ile yazılabilir, özel CUDA eklentisi gerektirmez. RTX 3070 laptopta tahmini süre **15–30 sn**, yani **+20 hız bonusu**. Video kareleri aynı hatta ek görüş olarak girer (**+5**). Kişi 2 ve 3, test saatinde diğer iki laptopta **paralel** üretilir (**+10**).

Hedef puan: **~120–130 / 135**.

---

## 1. Yarışmanın gerçek kuralları: nerede puan var, nerede elenirsiniz

### 1.1 Puan haritası (öncelik sırasıyla)

| Kalem | Puan | Ne kazandırır | Not |
|---|---|---|---|
| A. Benzerlik (Kişi 1) | 40 | Doğru geometri + keskin, dikişsiz foto doku | Jüri gözle bakar, gerçek fotoğrafla **aynı açılardan** yan yana koyar |
| Hız < 1 dk | **+20** | Hazır yüklenmiş modeller + optimizasyonlu hat | Tek başına "Araçlar 24 puanı" kadar değerli |
| B1. 6 temel araç | 24 | Morph target + mm doğruluğu | Yumuşak geçiş, simetri, anatomi |
| C1. Zorunlu arayüz | ~12 | Three.js ile kolay | F1, F2, F5, F7–F12 |
| D. Sunum | 10 | Lisans + donanım + KVKK + jüri soruları | 5 dk, 5–7 slayt |
| C2. Ölçüm, fark haritası, pafta, süre, mobil | ~8 | Hepsi ön uçta, morph verisiyle bedavaya yakın | |
| B2. 6 ek araç | 6 | Aynı altyapıyla, araç başına ~30 dk | |
| Video bonusu | +5 | Kareler geometride ve dokuda **aktif** kullanılmalı | |
| Kişi 2 + Kişi 3 | +10 | Hat otomatikse bedava | Diğer laptoplarda paralel üretin |

### 1.2 Kırmızı çizgiler (0 puan riskleri)

- **Kişi 1 modeli 10 dk içinde çıkmazsa takım puan alamaz.** Hattın her adımına zaman aşımı ve **yedek yol** koyun (bkz. §8). Örneğin VGGT çökerse yalnız landmark ile oturtmaya düşülsün.
- **Dokusuz (gri) mesh veya 2D rötüş → A = 0.**
- **Ücretli ya da kapalı 3D API yasak.** Açık modeller ve kodlama asistanları serbest.
- **Ekran kaydında saat görünmeli.** Windows görev çubuğunda saniyeli saat açılmalı, uygulama içinde kronometre olmalı. OBS ile tüm ekran kaydedilmeli. Hız, kayıtta "fotoğraf yüklendi" anından "düzenlenebilir model ekranda" anına kadar ölçülür.
- **12:30'da kod dondurulur, sürüm etiketlenir.** Test üretimi bu sürümle yapılır. 13:00'te panel kapanır.

### 1.3 Gözden kaçabilecek önemli ayrıntılar

1. **"Model ekranda görünene kadar" süresi ölçülür.** Bu yüzden 6 temel aracın morph'ları ve doku hazır olunca model hemen gösterilmeli. Ek araçlar, fark haritası gibi işler arka planda sonradan hesaplanabilir.
2. **Süre yüklemeyle başlar, model yükleme süresiyle değil.** Sunucu açılırken bütün ağlar GPU'ya yüklenip bir kez "ısıtılmalı" (warm‑up). Bu, 30–60 sn'lik kazanç demek.
3. **Jüri "ortalama burun" mu diye özellikle bakıyor** (A3, A4 ve jüri sorusu 4). Burun incelemesi bu yüzden ayrı bir adım olmalı ve sunumda önce/sonra kanıtıyla gösterilmeli.
4. **"Kaydırıcıdaki mm modelde gerçekten o kadar mı?"** (jüri sorusu 5). Model metrik ölçekte olmalı (iris kalibrasyonu). Arayüz, uygulanan değeri ölçülen değerle birlikte göstermeli, örneğin "hedef 2,0 mm → ölçülen 1,97 mm".
5. *(Güncelleme 5 Aralık: takım kararıyla bu kısıt kaldırıldı; Plan B geliştirme setini Colab ve Kaggle'da işliyor ve test günü Colab'da üretebiliyor. Ayrıntı `plan_b_pixel3dmm.md` §2, §10, §11.)* **KVKK: gönüllü fotoğrafları internete yüklenemez.** Bu yüzden **Colab Pro ve Kaggle, geliştirme setiyle ya da gizli test setiyle kullanılamaz.** Bunlar yalnız kamuya açık veriyle veya takımın kendi (rızalı) fotoğraflarıyla deney için kullanılabilir. Test üretimi laptoplarda yapılmalı.
6. **Kullanım hakkı Pro Sicht'e ait.** Mümkün olan yerde ticari kullanıma açık lisanslı bileşen seçmek jüride artı izlenim bırakır. Ticari olmayanlar README'de **ayrıca işaretlenmek zorunda**.
7. **Windows yolu sorunu.** Proje klasörü `C:\Users\MSİ\...` altında. Yoldaki "İ" harfi bazı Python ve CUDA araçlarını bozabilir; PDF okurken bile kodlama hatası çıktı. **Kodu `C:\hack\` gibi ASCII bir yola koyun.**

---

## 2. Donanım stratejisi

| Cihaz | Rol | Dikkat |
|---|---|---|
| **RTX 3070 laptop #1** | **Ana üretim makinesi** (Kişi 1 testi + ekran kaydı) | Ampere: bf16/fp16, 8 GB VRAM. En olgun yazılım desteği. |
| **RTX 3070 laptop #2** | Yedek ve **Kişi 2** üretimi (paralel) | Ortam #1'in birebir kopyası olmalı (aynı `requirements.txt` / conda env). |
| **RTX 5050 laptop** *(güncelleme: planlarda kullanılmıyor)* | Ön uç geliştirme + **Kişi 3** üretimi | Blackwell (sm_120): **PyTorch ≥ 2.7 + CUDA 12.8 wheel şart**. Özel CUDA eklentileri (nvdiffrast, gsplat, pytorch3d) yeniden derleme ister ve riskli. Saf PyTorch hattı burada da sorunsuz çalışır. |
| **Colab Pro (A100, 40/80 GB)** | **Ağır model keşfi:** Pixel3DMM, UIKA, (kodu çıkarsa) Skullptor gibi yavaş/büyük modelleri kamuya açık veriyle veya takımın kendi rızalı fotoğraflarıyla hızla denemek; VGGT ile MapAnything kalite kıyası; ONNX dönüştürme | Gönüllü verisi **yasak** (KVKK: "internete yüklenmez"). Test saatinde kullanılmaz; ayrıca yükleme gecikmesi hız ölçümünü bozar. |
| **Kaggle (T4, 16 GB)** | İkinci deney makinesi: uzun süren işler (ör. parametre taraması, toplu kıyas) A100'ü meşgul etmesin diye | T4 (Turing) **bf16 desteklemez**, fp16 kullanılmalı. Aynı KVKK kuralı geçerli. |

**Mimari kararı:** Özel CUDA eklentisi olmayan **saf PyTorch + ONNX Runtime** hattı. Gerekçeler:
(a) Windows'ta derleme riski yok, (b) 5050'de de çalışır, (c) lisans temiz kalır (nvdiffrast NVIDIA'nın ticari olmayan lisansıyla gelir).
Rasterleştirme gerekirse PyTorch tensörleriyle basit bir z‑buffer yazılabilir. Alternatifler: Open3D `RaycastingScene` (MIT), moderngl (MIT).

---

## 3. Önerilen mimari (uçtan uca)

```
[Tarayıcı] 3 foto (+ ±90° profil) (+ 5–10 sn video)
   │  (localhost upload — süre burada başlar; ekranda kronometre)
   ▼
[FastAPI + PyTorch, modeller önceden GPU'da]
 1) Kalite & poz kontrolü ─ MediaPipe Face Landmarker (478 nokta + iris), bulanıklık, ışık, yaw
 2) Yüz parçalama (face parsing) ─ BiSeNet (ONNX): ten / burun / saç / kulak / boyun maskeleri
 3) Video → 8–12 en iyi kare (keskinlik + açı çeşitliliği)
 4) Kamera + nokta bulutu ─ VGGT-1B (veya MapAnything-Apache) — yüz kırpılmış girdiler
 5) FLAME 2023 Open oturtma ─ landmark + nokta bulutu + kontur kayıpları, kişi başına tek şekil
 6) Burun inceltme ─ burun bölgesinde vertex ofsetleri (profil/çapraz kontur + nokta bulutu)
 7) Metrik ölçek ─ iris çapı 11.7 mm → model birimi = gerçek mm
 8) Doku ─ UV'ye izdüşüm, görünürlük ağırlığı, renk eşitleme, çok bantlı harmanlama, boşluk doldurma
 9) Araç morph'ları ─ 6 temel (önce) + 6 ek (arka planda), Laplace/biharmonik deformasyon
10) GLB (doku + morph target) + metadata JSON
   ▼
[Three.js] döndür/yakınlaştır, 6 sabit görünüm, araç→kamera, yan yana + perde, ölçüm, ısı haritası, pafta
```

### 3.1 Adım adım ayrıntılar ve gerekçeler

**1) Kalite ve poz kontrolü (F2).** MediaPipe Face Landmarker (Apache 2.0) 478 nokta ve iris noktaları verir; tarayıcıda da çalışır. Fotoğraf seçilir seçilmez istemcide şunlar kontrol edilir:
- Yüz var mı?
- Yaw açısı ≈0° / ≈+45° / ≈−45° mi? Sağ ve sol yanlış alana yüklendiyse "Bu fotoğraf sola dönük görünüyor" uyarısı.
- Bulanıklık (Laplacian varyansı), ışık (histogram: çok karanlık ya da patlamış).
- Yüz kadrajın ne kadarını kaplıyor?
- Gözler açık mı, gözlük var mı (gözlük için basit bir sınıflandırıcı ya da parsing'deki "eyeglass" sınıfı)?

Mesajlar teknik olmayan dille yazılır: "Fotoğraf bulanık, telefonu sabit tutup tekrar çekin."

**2) Yüz parçalama.** [yakhyo/face-parsing](https://yakhyo.github.io/blog/2024/11/face-parsing-bisenet/) BiSeNet ResNet18 modelinin ONNX ağırlığı ~43 MB, 19 sınıf (ten, burun, saç, kulak, boyun, gözlük…), ms mertebesinde çalışır. CelebAMask‑HQ ile eğitildiği için ticari olmayan olarak işaretlenmeli. Alternatif: [jonathandinu/face-parsing](https://huggingface.co/jonathandinu/face-parsing) SegFormer (daha iyi ama ağır, lisansı ticari değil).
Kullanım yerleri: burun konturu, saç ve ten ayrımı (doku harmanlamada saçın yüze taşmasını önler), kafa siluetini çıkarma.

**3) Video kare seçimi (F13, +5).** 5–10 sn'lik videodan her kareye MediaPipe çalıştırılır (hızlı), yaw değeri çıkarılır. −60°…+60° aralığı 8–12 kutuya bölünür. Her kutudan **en keskin** kare seçilir. Bu kareler hem **4. adıma** (geometri) hem **8. adıma** (doku: kulak, çene altı ve burun yanları için ek görüş) girer. Böylece video "aktif kullanılıyor" koşulu belgelenmiş olur; sunumda videolu ve videosuz farkı gösterilmeli.

**4) Kamera ve nokta bulutu: az görüntüden geometri.**
- [VGGT](https://huggingface.co/facebook/VGGT-1B-Commercial) (Meta, CVPR 2025): resmi README'ye göre 10 karede H100'de ~0,14 sn. Kod ticari kullanıma açık. Orijinal ağırlık CC‑BY‑NC; **VGGT‑1B‑Commercial** ağırlığı form ile otomatik onaylanıyor.
  Bellek uyarısı: bir 3. taraf kaynağa göre 3 kare 518 px'te 12 GB'lık bir RTX 3060'ta ~9,4 GB tepe bellek ve ~7 sn sürmüş; büyük olasılıkla fp32. **8 GB'lık 3070'te bf16 ile ilk 2 saatte ölçülmeli.**
- [MapAnything](https://huggingface.co/facebook/map-anything-apache) (Meta, 3DV 2026): **Apache 2.0** ağırlık (`facebook/map-anything-apache`) var ve **metrik ölçek** veriyor. Lisans açısından en temiz seçenek.
- [π³ / Pi3X](https://github.com/yyfz/Pi3): VGGT'den hızlı (57 FPS'e karşı 43 FPS) ve sıralamadan bağımsız. Kod BSD ama ağırlık CC‑BY‑NC.
- [Depth Anything 3](https://huggingface.co/depth-anything/DA3-BASE): BASE ağırlık Apache 2.0, GIANT ise ticari değil. Hafif yedek olarak düşünülebilir.

**Hile gibi ama meşru:** Bu modellere tam kare değil, **yüz/kafa kırpılmış** görüntü verin. 518 px'in tamamı kafaya gider. Hem burun ayrıntısı artar hem süre ve bellek düşer.

**5) FLAME 2023 Open oturtma (kişiye özgü şekil).**
[FLAME 2023 Open](https://flame.is.tue.mpg.de/modellicense.html) CC‑BY‑4.0 lisanslı; ücretsiz kayıtla indirilir. Önceki FLAME sürümleri yalnız ticari olmayan araştırma içindir. Sabit topolojisi (5023 vertex) sayesinde burun bölgeleri bir kez tanımlanır, her kişide aynı vertex numaralarıyla çalışır. `FLAME_masks.pkl` içinde hazır bölge maskeleri var ('nose', 'face', 'scalp' vb.; indirince anahtarlar kontrol edilmeli).

Optimize edilecekler: şekil β (önce 100, sonra 300 bileşen), ifade (nötr için sıfıra düzenlileştirilmiş), çene, global ölçek, kameralar (VGGT'den başlatılıp ince ayarlanır).

Kayıp fonksiyonları:
- **2D landmark yeniden izdüşüm hatası.** MediaPipe 478 → FLAME eşlemesi (`mediapipe_landmark_embedding.npz`, MICA/FLAME ekosistemi; lisansı kontrol edilmeli, gerekirse kendimiz çıkarırız).
- **Nokta bulutuna yüzey mesafesi** (point‑to‑plane, sağlam/robust kayıp).
- **Kontur kaybı:** mesh'in her görüşteki siluet vertexleri (normal·bakış ≈ 0) ile parsing maskesinin kontur noktaları arasında 2D chamfer. **Diferansiyel rasterleştirici gerekmez**, saf PyTorch.
- Şekil önseli (β²) ve simetri önseli (hafif).

Hız: kapalı form başlatma (landmark ile Procrustes/PnP) + kabadan inceye + 150–300 Adam/L‑BFGS adımı. Tüm görüşler tek tensörde işlenir. GPU'da **birkaç saniye** beklenir.

**6) Burun inceltme: "ortalama değil, kişinin burnu" (A3 ve A4'ün anahtarı).**
FLAME'in burun bölgesi kaba olduğu için burun maskesine (+ çevresine yumuşak geçiş bandı) 1 kez Loop alt bölme uygulanır ve **vertex başına ofset** optimize edilir:
- **±45° ve ±90° fotoğraflarda burun profil konturu:** kemer, uç, kolumella ve subnazal. A3'ü belirleyen kanıt bu. Profil fotoğrafları isteğe bağlı olsa da yükleme alanı açılmalı; rapor da bunu "A3'ü belirleyici biçimde yükseltir" diye vurguluyor.
- **Ön fotoğrafta burun kanadı genişliği:** parsing'deki "nose" maskesinin sol‑sağ sınırları. A4 için.
- Nokta bulutu ve Laplace düzgünlüğü: delik, sivri çıkıntı ve basamak oluşmaz (A5).

Bu adım jüri sorusu 3'ün ("hazır modelin üzerine kendiniz ne eklediniz?") ve 4'ün cevabıdır. Sunumda **sadece FLAME** ile **FLAME + burun inceltme** profil karşılaştırması gösterilmeli.

İsteğe bağlı (seviye 2): saç ve kafa hacmi için kafa derisi bölgesinde normal yönünde ofset; ön ve profil siluete oturtulur. Kel kafa görüntüsü ve "yassı kafa" izlenimi (A5 uyarısı) azalır.

**7) Metrik ölçek (mm doğruluğu).**
Yatay iris çapı insanlarda yaklaşık **11,7 ± 0,5 mm**; [Google MediaPipe Iris](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/) bu varsayımla %4,3 ortalama derinlik hatası raporluyor. Ön fotoğraftaki iris çapı (piksel) ile 3D modeldeki göz bölgesi birlikte ölçeği verir. Ek kontrol olarak MapAnything'in metrik çıktısı ve göz bebekleri arası mesafe (ortalama ~63 mm) kullanılabilir.
Sonuç: model birimi = gerçek mm. "2 mm" kaydırıcı gerçekten ~2 mm demek.

**8) Doku: gerçekçiliğin ikinci yarısı (A2).**
- Fotoğraflar **tam çözünürlükte** kullanılır (VGGT'ye verilen 518 px değil). UV haritası 2048² (hızlı) veya 4096² (yüz için).
- Her texel'in 3D noktası her görüşe izdüşürülür. **Görünürlük** z‑buffer ile denetlenir. **Ağırlık** = cos(normal, bakış)^k × parsing maskesi (saç, gözlük, arka plan dışlanır) × kenardan uzaklık.
- **Renk eşitleme:** çapraz görüşlerin renk ortalaması ve sapması, ortak bölgede ön görüşe göre eşlenir. Çapraz fotoğraflardaki pozlama farkından doğan "yamalı" görünüm böylece kaybolur.
- **Çok bantlı harmanlama:** düşük frekanslar ağırlıklı ortalamayla birleştirilir (dikiş yok), yüksek frekanslar texel başına **en iyi görüşten** alınır (bulanıklık yok). Bu klasik yöntem hem "dikiş izi yok" hem "bulanık değil" şartını aynı anda sağlar. Benzer bir yaklaşım: [laptop webcam avatarı makalesi](https://arxiv.org/html/2502.02468v1).
- **Görülmeyen alanlar** (ense, kafa arkası) için harmonik doldurma veya `cv2.inpaint` ile ten/saç ortalama rengine yumuşak geçiş.
- Göz küreleri FLAME'deki ayrı mesh'lerle ön fotoğraftan dokulanır; gözler düz bir yüzeye boyanmış gibi görünmez.

**Görsel gerçekçilik ipuçları (Three.js):**
- `texture.colorSpace = SRGBColorSpace` ayarlanmalı. Unutulursa doku soluk görünür; en sık yapılan hata budur.
- Dokuda fotoğrafın ışığı zaten "pişmiş" durumda. Bu yüzden **yüksek ortam ışığı + zayıf ana ışık** fotoğrafa en çok benzeyen sonucu verir. Arayüze "Doğal görünüm / Analiz ışığı" anahtarı konmalı; analiz modunda burun değişikliği gölgelerle daha iyi okunur.

**9) Burun araçları: morph target yaklaşımı (B, 30 puan).**
> **Güncelleme (5 Aralık):** Plan A bunun yerine Plan C'nin yaklaşımını benimsedi: araçlar `assets/tools.json`'da tanımlanır, ağırlıklar şablonda bir kez jeodezik + smoothstep ile hesaplanır, deformasyon tarayıcıda uygulanır ve mm testleriyle doğrulanır (`plan_a_flame_fit.md` §5.1). Dönme gibi doğrusal olmayan araçlar böylece yaklaşıksız uygulanır. Aşağıdaki morph target yöntemi yedek olarak geçerli.

Her kişi için arka uçta, her araç için **birim değer** (1 mm veya 1°) başına bir vertex yer değiştirme alanı hesaplanır ve GLB'ye **morph target** olarak gömülür. Tarayıcıda kaydırıcı yalnızca `morphTargetInfluences` değerini değiştirir: 60 FPS, gecikme yok. Asimetrik aralıklar (−4/+2) ve doğrusal olmayan araçlar için **artı ve eksi ayrı morph** kullanılır (parçalı doğrusal).

Deformasyon tekniği: sabit bölge sınırıyla **biharmonik/Laplace deformasyon**. "Tutamak" vertexleri hedefe taşınır, bölge kenarı sabit tutulur, ara bölge pürüzsüz dağılır; seyrek sistemin çarpanlara ayrılması bir kez yapılır. Böylece basamak, yırtılma ve delik oluşmaz, UV sabit kaldığı için doku bozulmaz.
Simetri: FLAME şablonu simetrik olduğundan sağ‑sol vertex eşleşmesi bir kez çıkarılır; genişlik araçları iki tarafa eşit uygulanır.

| # | Araç | Uygulama fikri |
|---|---|---|
| 1 | Kemer −4/+2 mm | Sırt vertexleri, nazion–uç doğrusuna dik yönde (arkaya/öne); ağırlık kemerin tepesinde en yüksek |
| 2 | Uç çıkıklığı ±4 mm | Uç lobülü yüz düzlemine dik eksende ötelenir |
| 3 | Uç kalkıklığı ±15° | Uç + kolumella, kanat kıvrımından geçen sol‑sağ eksen etrafında döner; nazolabial açı ölçülür |
| 4 | Uç genişliği −3/+1 mm | Uç tanımlayıcı noktalar yanal yönde (her taraf mm/2) |
| 5 | Kanat tabanı −4/+2 mm | Kanat tabanı vertexleri içe/dışa (her taraf mm/2) |
| 6 | Sırt genişliği ±2 mm | Sırt yan duvarları yanal yönde |
| 7 | Burun kökü ±3 mm | Nazion bölgesi öne/arkaya |
| 8 | Uzunluk ±5 mm | Uç, sırt ekseni boyunca |
| 9 | Delikler arası köprü ±3 mm | Kolumella aşağı/yukarı ("columella show") |
| 10 | Kanat açıklığı ±2 mm | Kanat kenarları dışa doğru döner |
| 11 | Eğrilik 0–100 % | Burun vertexleri, ayna simetriklerinin ortalamasına t oranında çekilir |
| 12 | Uç üstü çukurluğu ±2 mm | Supratip noktası içe/dışa |

**Anatomik noktaları bir kez belirleyin.** Bir takım üyesi Blender'da FLAME şablonu üzerinde şu vertex numaralarını işaretler: nazion, rinion, supratip, pronazale, kolumella, subnazale, sağ/sol alar kıvrım, sağ/sol alare, uç tanımlayıcı noktalar. Bu numaralar her kişide geçerlidir (sabit topoloji). Ölçüm çizgileri (F15) de aynı noktalardan çizilir.

**mm doğrulama (jüri sorusu 5).** Her araç değişiminden sonra arka uç ya da tarayıcı ilgili ölçüyü (ör. pronazale'nin yüz düzlemine uzaklığı) yeniden hesaplar ve ekranda "hedef / ölçülen" olarak gösterir. Ek olarak birim testleri yazılır: her araç ±maks değerde → ölçülen fark < 0,1 mm.

**10) Dışa aktarma (F12).** Düzenlenmemiş dokulu GLB (morph'lar sıfırda) + `changes.json` (`{tool, unit, value, timestamp}` listesi + sürüm + kişi kimliği). İsteğe bağlı: OBJ + MTL + PNG.

### 3.2 Arayüz (C, 20 puan): hepsi Three.js ile

| Gereksinim | Uygulama |
|---|---|
| F5 döndür/yakınlaştır | `OrbitControls` (dokunma desteği hazır, F19'a da yarar) |
| Otomatik hizalama | FLAME kanonik eksenleri + Frankfurt yatay düzlemi (tragion–orbitale). Klinik fotoğraf standardı olduğu için sunumda söylenmeli. |
| F10 6 görünüm | Sabit kamera ön ayarları: 0°, ±45°, ±90°, alt. Öncesi ve sonrası aynı kamerayla. |
| F7 araca göre kamera | Araç seçilince kamera ilgili ön ayara yumuşak geçişle (tween) döner |
| F8 yan yana | Tek renderer'da iki viewport (scissor) veya iki canvas, ortak kamera |
| F9 perde | Aynı kare iki kez çizilir (öncesi: morph=0, sonrası: morph=değerler), `setScissor` sürüklenen çizgiye göre ayarlanır |
| F11 geri al/sıfırla | Komut yığını (undo stack) |
| F15 ölçüm | Anatomik noktalar arası çizgi ve açılar (alın–burun, burun–dudak açısı, uç çıkıklığı, uzunluk; önden orta çizgi; alttan kanat tabanı) |
| F16 mm fark haritası | Vertex başına \|Σ morph × değer\| (mm) → renk skalası (0–4 mm) + renk çubuğu, her görünümde |
| F17 pafta | 6 görünüm × (öncesi, sonrası) offscreen render → tek PNG/PDF (jsPDF) |
| F18 süre | Yükleme anından itibaren canlı kronometre + adım adım ilerleme ("Yüz bulunuyor… Şekil oturtuluyor… Doku…") |
| F19 mobil | Esnek CSS düzeni, büyük kaydırıcılar, dokunmatik |

---

## 4. Hız: <1 dk nasıl garanti edilir (+20)

### 4.1 Tahmini süre bütçesi (RTX 3070 laptop, ilk gün ölçülmeli)

| Adım | Tahmin |
|---|---|
| Yükleme (localhost) + çözme | < 0,5 sn |
| MediaPipe + parsing (3–5 foto + 10 kare) | ~0,5–1 sn |
| VGGT/MapAnything (≤ 13 görüntü, bf16, kırpılmış) | ~1–5 sn |
| FLAME oturtma | ~3–8 sn |
| Burun inceltme | ~2–5 sn |
| Doku (2048², GPU'da `grid_sample`) | ~2–5 sn |
| 6 temel araç morph'u | < 1 sn |
| GLB yazma + tarayıcıya yükleme | ~1 sn |
| **Toplam** | **~10–25 sn** |

### 4.2 "Kaliteli ama yavaş modeli hızlandırma" teknikleri

1. **Sıcak başlangıç:** tüm modeller sunucu açılışında GPU'ya yüklenir ve sahte bir girdiyle ısıtılır (`cudnn.benchmark = True`). Ölçülen süreye model yükleme girmez.
2. **Karışık hassasiyet:** `torch.autocast(dtype=torch.bfloat16)`, TF32 açık. PyTorch'un SDPA'sı flash/bellek‑verimli attention'ı otomatik seçer.
3. **Akıllı kırpma:** ağa yalnız kafa bölgesi verilir. Daha az piksel, daha çok ayrıntı.
4. **Kare sayısını sınırlama:** videodan 8–12 kare yeter. VGGT süresi kare sayısıyla süper‑doğrusal artar (resmi tabloda 10 kare 0,14 sn, 100 kare 3,1 sn).
5. **İyi başlatma, az iterasyon:** kapalı form landmark başlatma + kabadan inceye + erken durdurma. Önce 100 bileşen, sonra 300.
6. **Paralellik:** parsing, kare seçimi ve doku ön hazırlığı geometriyle aynı anda farklı thread/CUDA stream'lerinde çalışır.
7. **Önce göster, sonra cilala:** model + 6 temel araç hazır olunca ekrana gelir (süre burada durur). Ek araçlar ve fark haritası verisi arka planda tamamlanır.
8. **ONNX Runtime GPU** küçük ağlar (parsing) için hızlıdır. `torch.compile` Windows'ta riskli: triton‑windows mevcut ama bir laptop ölçümünde düz PyTorch'tan yavaş çıkmış. **Önerilmez.** TensorRT'ye 24 saatte zaman harcanmamalı.
9. **Üretici model kullanılırsa** (ör. kafa arkası doku tamamlama): 1–4 adımlı "turbo/LCM" varyantları, düşük çözünürlük, yalnız görülmeyen bölge. Ama klasik doldurma büyük olasılıkla yeterli; bu riskli bir yan yol.
10. **Test saatinde paralel üretim:** Kişi 1 laptop #1'de, Kişi 2 laptop #2'de, Kişi 3 5050'de aynı anda *(güncelleme: 5050 yerine Colab A100; dağılım Plan A §7)*. Her laptop kendi saatli ekran kaydını alır.

---

## 5. Alternatif ve ek modeller (araştırılan tümü)

### 5.1 Geometri ve kamera (çok görüntü)

| Model | Ne verir | Hız | Lisans | Karar |
|---|---|---|---|---|
| [VGGT-1B](https://huggingface.co/facebook/VGGT-1B-Commercial) | Kamera, derinlik, nokta haritası | <1 sn (H100) | Kod ticari kullanıma açık; **Commercial** ağırlık formla açılır, orijinali NC | **Birincil aday** |
| [MapAnything](https://huggingface.co/facebook/map-anything-apache) | Metrik 3D + kamera | Hızlı, ileri beslemeli | **Apache 2.0** ağırlık var | **Lisans açısından en iyi**; VGGT ile kıyaslanmalı |
| [π³ / Pi3X](https://github.com/yyfz/Pi3) | Kamera + nokta haritası | VGGT'den hızlı | Kod BSD, ağırlık NC | Yedek |
| [Depth Anything 3](https://huggingface.co/depth-anything/DA3-BASE) | Çok görüşlü derinlik | Hızlı | BASE Apache, GIANT NC | Hafif yedek |
| [FLARE](https://github.com/robbyant-research/FLARE) | 2–8 görüntüden geometri + kamera | <0,5 sn | Kontrol edilmeli | Opsiyonel |

### 5.2 Yüze özel oturtma ve detay

| Model | Not | Lisans | Karar |
|---|---|---|---|
| [Pixel3DMM](https://github.com/SimonGiebenhain/pixel3dmm) | Piksel başına UV koordinatı + normal tahmini → çok doğru FLAME oturtma | CC‑BY‑NC | Kalite referansı. Yavaş olabilir; ilk saatlerde süre ölçülmeli |
| [Skullptor](https://ubisoft-laforge.github.io/character/skullptor) (CVPR 2026) | 3–10 görüntüden çok görüşlü normal tahmini + ters render; "fotogrametri kalitesi, saniyeler" | Kod yayınlanacağı duyuruldu; GitHub'da doğrulanamadı | Kod varsa en güçlü detay adayı. Raporda da öneriliyor |
| [Face Anything](https://kocasariumut.github.io/FaceAnything/) (2026) | Görüntü dizisinden derinlik + kanonik yüz koordinatları (ileri beslemeli) | Kod "yakında" | Takipte kalınmalı |
| SMIRK / MICA / DECA / EMOCA | Tek görüntüden FLAME tahmini | Kod MIT olabilir ama ağırlık ve FLAME bağımlılıkları NC | Yalnız başlatma için; burnu ortalamaya çeker |
| [VHAP](https://github.com/ShenhanQian/VHAP) | Çok görüşlü FLAME takibi + statik ofset | CC‑BY‑NC‑SA (fork bilgisi) | **Kod referansı:** ofset ve kontur kayıplarına bakılabilir |

### 5.3 Gaussian / avatar modelleri ("çok gerçekçi" ama riskli)

| Model | Not | Lisans | Karar |
|---|---|---|---|
| [UIKA](https://github.com/ant-research/UIKA) (CVPR 2026 Highlight) | Birden çok fotoğraf veya **telefon videosu** → animasyonlu Gaussian kafa; 4 girdi ~3,6 sn (görüşe bağlı modüller) | **MIT** (kod + ağırlık) | Çıktı Gaussian olduğu için GLB/OBJ+doku şartını doğrudan karşılamaz. İleri seviye deney: Gaussian görünüm + mesh dışa aktarma |
| [LAM](https://github.com/aigc3d/LAM) | Tek görüntüden FLAME tabanlı Gaussian kafa, ~1,4 sn | Apache | Tek görüntü, burun uydurulur. Önerilmez |
| [Avat3r](https://tobias-kirschstein.github.io/avat3r) | 4 görüntüden Gaussian kafa | Kod doğrulanamadı | — |
| [FaceLift](https://github.com/weijielyu/FaceLift) | Tek görüntü → çok görüş difüzyonu → Gaussian | Ağırlık: Adobe araştırma lisansı | Uydurur. Önerilmez |
| [MeshLAM](https://meshlam.github.io/) (CVPR 2026) | Tek görüntüden dokulu mesh, saniyeler | Kod doğrulanamadı | Tek görüntü, takipte |
| GaussianAvatars | FLAME üçgenlerine bağlı Gaussian'lar; mesh deforme olunca Gaussian'lar da takip eder | Gaussian‑splatting lisansı (NC) | **Fikir olarak değerli:** burun morph'u Gaussian'ları da taşır. 24 saatte riskli |

**Sonuç:** Ana hat mesh + foto doku olmalı. Gaussian yalnızca 18. saatten sonra her şey bittiyse "gerçekçilik modu" olarak denenebilir.

### 5.4 Yardımcı

| Bileşen | Lisans |
|---|---|
| [MediaPipe Face Landmarker](https://chuoling.github.io/mediapipe/solutions/iris.html) | Apache 2.0 |
| [FLAME 2023 Open](https://flame.is.tue.mpg.de/modellicense.html) | CC‑BY‑4.0 (FLAME'in hazır doku uzayı NC; biz kullanmayacağız) |
| BiSeNet face parsing (yakhyo) | Kod lisansı kontrol edilmeli; CelebAMask‑HQ verisi NC → README'de işaretle |
| Three.js | MIT |
| FastAPI, PyTorch, trimesh, OpenCV, Open3D | MIT / BSD / Apache |
| nvdiffrast | NVIDIA lisansı (NC). **Kullanmıyoruz**; gerekçe sunumda söylenebilir |

---

## 6. Veri

### 6.1 Öncelik sırası

1. **Etkinlik geliştirme seti** (açılışta verilir): birkaç gönüllünün ön, ±45°, ±90° fotoğrafları ve kısa videoları. Ana doğrulama seti. KVKK: yalnız yerel diskte tutulur, Colab ve Kaggle'a yüklenmez, etkinlik sonunda silinir. *(Güncelleme: takım kararıyla Plan B için Drive ve Kaggle'daki özel klasörlere de yüklenir.)*
2. **Takımın kendi çekimleri** (en değerli ek veri, hemen erişilebilir): 4 kişi × (ön, ±45°, ±90°, 5–10 sn video), rapordaki çekim protokolüyle. Üstüne **kötü örnekler** çekilir: bulanık, karanlık, gözlüklü, yanlış poz; bunlar F2 uyarılarını test eder.
   - **mm doğrulaması için altın fikir:** her takım üyesinin burun kanat tabanı genişliği ve burun uzunluğu **kumpas ya da cetvelle** ölçülür, modelde ölçülenle karşılaştırılır. "Gerçek ölçüyle hata ±X mm" cümlesi sunumda çok güçlü durur (jüri sorusu 5).
3. **Kamuya açık veri** (onay gerektirdiği için 24 saatte yetişmeyebilir; yine de hemen başvurulabilir):
   - [H3DS](https://github.com/CrisalixSA/h3ds): 360° görüntüler + kamera + gerçek kafa taramaları (23 kişi). Akademik e‑postayla token alınır, değerlendirme fonksiyonu hazır. İlginç bilgi: hazırlayan **Crisalix**, bir estetik simülasyon şirketi.
   - [NeRSemble](https://kaldir.vc.cit.tum.de/nersemble_benchmark/): 16 kameralı çok görüşlü video, 425 kişi; onay "genelde 1 gün içinde".
   - [REALY](https://github.com/czh-98/REALY): **burun bölgesi ayrı** puanlanan değerlendirme (sözleşme gerekiyor).
   - NoW benchmark, FaceScape, Multiface, [Ava‑256](https://www.meta.com/emerging-tech/codec-avatars/ava256/) (CC‑BY‑NC): çok görüşlü veya taramalı veri, hepsi başvuru ya da kayıt ister.
4. **Model varlıkları** (ilk saatte indirilmeli): FLAME 2023 Open (kayıt), `FLAME_masks.pkl`, MediaPipe `face_landmarker.task`, VGGT‑Commercial (form) veya `map-anything-apache`, BiSeNet ONNX.

### 6.2 Değerlendirme protokolü (otomatik ölçüm yok, jüri gözle bakıyor)

Jüriyi taklit edin: her test kişisinde model **gerçek fotoğrafla aynı açılardan** render edilir. Fotoğraf ile render arasına yarı saydam bindirme ve perde konur. Bu ekran hem iç QA aracıdır hem sunumda doğrudan gösterilebilir. Ek olarak burun bölgesinde fotoğraf‑render siluet IoU'su ve landmark hatası (piksel) hesaplanır; ayarlar bu sayılara göre yapılır.

---

## 7. Literatürden öne geçirecek notlar (sunuma da girer)

- **Tek görüntü ve üretici modeller burnu ortalar veya uydurur:** raporun kendi uyarısı (s.9). Çok görüşlü ve siluet kısıtlı oturtma bu sorunun bilinen çözümü. Pixel3DMM, Skullptor ve Face Anything gibi 2025–2026 çalışmaları da "yoğun ekran‑uzayı ipuçları + oturtma" yönüne gidiyor.
- **REALY benchmark'ı** yüzü bölgelere ayırarak (burun, ağız, alın, yanak) değerlendiriyor. Bölgesel doğruluk, ortalama yüz hatasından farklı bir ölçü. Bizim burun inceltme adımımız bu bulguya dayanıyor.
- **Iris ile metrik ölçek** (11,7 ± 0,5 mm, MediaPipe Iris; ~%4 derinlik hatası).
- **Laplacian piramit ile ışık farkı giderme:** ışığı dengesiz doku için yüksek frekanslar kişiden, düşük frekanslar dengeli kaynaktan alınır ([2502.02468](https://arxiv.org/html/2502.02468v1)).
- **Klinik gerçeklik:** 3D rinoplasti simülasyonu ile gerçek sonuçların morfometrik kıyaslandığı 2025 çalışması ([PMC12493035](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12493035/)). Problem tanımı slaytında motivasyon olarak kullanılabilir.
- **Sabit topoloji = araçlar her kişide aynı vertexlerde:** raporun önerdiği mimarinin gerekçesi; jüriye bu dille anlatılmalı.

---

## 8. Risk yönetimi: seviyeli teslim

| Seviye | İçerik | Hedef saat | Puan güvencesi |
|---|---|---|---|
| **L0 (güvenlik ağı)** | Landmark ile FLAME oturtma + foto doku + Three.js görüntüleyici + 6 araç + F1/F2/F5/F7–F12 | ~8. saat | Ki 1 kesin çıkar, A > 0, B ve C dolu |
| **L1** | Profil/çapraz kontur ile burun inceltme + iris ölçeği + mm doğrulama | ~13. saat | A3, A4 ve D yükselir |
| **L2** | VGGT/MapAnything nokta bulutu + video kareleri (geometri + doku) + saç hacmi | ~16. saat | +5 video, A1 ve A5 yükselir |
| **L3** | 6 ek araç, F15–F19, pafta, ısı haritası | ~18. saat | +6, +8 |
| **L4 (opsiyonel)** | Gaussian görünüm modu, Skullptor/Pixel3DMM denemesi | Ancak her şey bittiyse | — |

**Yedek hat:** her adımın zaman aşımı ve try/except ile bir alt seviyeye düşme yolu olmalı. Örneğin VGGT bellek hatası verirse yalnız landmark + kontur ile devam edilir. "Model hiç çıkmadı" senaryosu olmamalı.

**Prova:** Saat 11:00 civarında 12:30–13:00 protokolünün tam provası yapılmalı. OBS açık, saniyeli saat görünür, 3 laptopta paralel üretim, GLB ve JSON yükleme klasörleri hazır, dosya adları belli.

---

## 9. 4 kişilik iş bölümü önerisi

| Kişi | Sorumluluk |
|---|---|
| **A: Geometri** | Ortam kurulumu (3070), FLAME oturtma, VGGT/MapAnything, burun inceltme, iris ölçeği, hız profili |
| **B: Doku ve dışa aktarma** | UV izdüşümü, görünürlük, renk eşitleme, çok bantlı harmanlama, boşluk doldurma, GLB + morph yazımı, JSON |
| **C: Ön uç** | Three.js görüntüleyici, yükleme ekranı + F2 mesajları, 6 görünüm, araç→kamera, yan yana/perde, ısı haritası, ölçüm, pafta, kronometre, mobil |
| **D: Araçlar, QA ve sunum** | Blender'da anatomik vertex numaraları, 12 aracın deformasyon tanımları, mm birim testleri, takım veri çekimi + kumpas ölçümü, README (lisans tablosu, NC işaretleri, donanım), sunum, ekran kaydı provası |

İlk 2 saat (herkes): FLAME kaydı ve indirme, ortam (`C:\hack`, Python 3.11, PyTorch cu12x), modellerin indirilmesi, VGGT ve MapAnything'in 3070'te bellek ve süre ölçümü, takım fotoğraf ve video çekimi.

---

## 10. Sunum ve teslim kontrol listesi (D, 10 puan)

- 5–7 slayt, ≤ 5 dk: Problem → Hat şeması (hangi model hangi adımda, neden) → Kişiye özgü burun kanıtı (önce/sonra profil) → mm doğrulama (hedef/ölçülen + kumpas karşılaştırması) → Canlı demo veya video → Lisans + donanım + KVKK + sınırlar.
- **Lisans tablosu:** her model ve kütüphane; NC olanlar README'de ⚠️ ile işaretli (zorunlu).
- **Donanım beyanı:** RTX 3070 laptop ×2 (Plan A), Colab Pro A100 (Plan B üretimi), Kaggle T4 (toplu değerlendirme ve yedek).
- **KVKK:** beyan, gerçekte ne yapıldıysa ona göre yazılır. Yalnız Plan A kullanıldıysa: "fotoğraflar yalnız localhost'ta işlendi, buluta yüklenmedi, etkinlik sonunda silinecek." Plan B kullanıldıysa: "fotoğraflar yalnız takımın özel Colab/Kaggle oturumlarında işlendi, paylaşılmadı, etkinlik sonunda silindi." Uygulamada "verileri sil" düğmesi konabilir.
- **Sınırlar:** saç modellenmiyor (yalnız hacim), burun deliği iç geometrisi sınırlı, ışık dokuya pişmiş, gözlük ve sakal zorlu durumlar. Daha fazla sürede: Skullptor tarzı normal tahmini, Gaussian görünüm, ışık arındırma.
- **Jüri soruları 1–8** için hazır cevaplar (bu belgedeki §3, §4, §5 ve §6'dan).
- Teslim: GitHub linki, README (kurulum, donanım, modeller ve lisanslar, mimari), her test kişisi için GLB + JSON, saatli ekran kaydı, 2–3 dk yedek demo videosu, sunum PDF.

---

## Kaynaklar

- Skullptor: [proje sayfası](https://ubisoft-laforge.github.io/character/skullptor) · [arXiv 2602.21100](https://arxiv.org/abs/2602.21100) · [Ubisoft duyurusu](https://www.ubisoft.com/en-us/studio/laforge/news/6OjEwYYCVdydDvDYStOXP6/skullptor-highfidelity-3d-head-reconstruction-in-seconds)
- Pixel3DMM: [GitHub](https://github.com/SimonGiebenhain/pixel3dmm) · [arXiv 2505.00615](https://arxiv.org/abs/2505.00615v1)
- VGGT: [VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial)
- MapAnything: [map-anything-apache](https://huggingface.co/facebook/map-anything-apache) · [arXiv 2509.13414](https://arxiv.org/html/2509.13414v1)
- π³: [GitHub](https://github.com/yyfz/Pi3) · [arXiv 2507.13347](https://arxiv.org/html/2507.13347v2)
- Depth Anything 3: [DA3-BASE](https://huggingface.co/depth-anything/DA3-BASE)
- FLARE: [GitHub](https://github.com/robbyant-research/FLARE)
- FLAME: [model lisansı](https://flame.is.tue.mpg.de/modellicense.html) · [site](https://flame.is.tue.mpg.de/)
- UIKA: [GitHub](https://github.com/ant-research/UIKA) · [arXiv 2601.07603](https://arxiv.org/html/2601.07603v1)
- LAM: [GitHub](https://github.com/aigc3d/LAM) · [proje](https://aigc3d.github.io/projects/LAM)
- Avat3r: [proje](https://tobias-kirschstein.github.io/avat3r) · FaceLift: [GitHub](https://github.com/weijielyu/FaceLift) · MeshLAM: [proje](https://meshlam.github.io/)
- Face Anything: [proje](https://kocasariumut.github.io/FaceAnything/) · [arXiv 2604.19702](https://arxiv.org/abs/2604.19702)
- VHAP: [fork bilgisi](https://github.com/ydvaayan/VHAP-mod) · GaussianAvatars: [arXiv 2312.02069](https://arxiv.org/html/2312.02069v2)
- Face parsing: [BiSeNet (yakhyo)](https://yakhyo.github.io/blog/2024/11/face-parsing-bisenet/) · [SegFormer (jonathandinu)](https://huggingface.co/jonathandinu/face-parsing)
- MediaPipe Iris: [Google Research blog](https://research.google/blog/mediapipe-iris-real-time-iris-tracking-depth-estimation/)
- Doku harmanlama: [arXiv 2502.02468](https://arxiv.org/html/2502.02468v1)
- Veri setleri: [H3DS](https://github.com/CrisalixSA/h3ds) · [NeRSemble](https://kaldir.vc.cit.tum.de/nersemble_benchmark/) · [REALY](https://github.com/czh-98/REALY) · [Ava-256](https://www.meta.com/emerging-tech/codec-avatars/ava256/)
- Blackwell/PyTorch: [RTX 5050 sm_120 tartışması](https://discuss.pytorch.org/t/rtx-5050-sm-120-support-timeline-when-in-stable-pytorch/224288)
- nvdiffrast lisansı: [TRELLIS issue #298](https://github.com/microsoft/TRELLIS/issues/298)
- Windows'ta torch.compile: [triton-windows](https://github.com/woct0rdho/triton-windows) · [laptop ölçümü](https://easydiffusion.github.io/blog/1756113601)
- Rinoplasti simülasyon doğruluğu: [PMC12493035](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12493035/)
