# Marmara Bölgesi Yapay Zekâ Hackathonu — Puanlama ve Kontrol Listesi (135 Puan)

**Konu:** Fotoğraftan 3D Burun Simülasyonu (Pro Sicht)  
**Toplam Tavan Puan:** **135 Puan** (**100 Temel Puan** + **35 Bonus Puan**)  
**Kritik Saatler:** `12:30` Kod Dondurma → `12:30–13:00` Gizli Test Üretimi & Ekran Kaydı → `13:00` Panel Teslimi (`hackathon.prosicht.com`) → `13:30` Sunum (Max 5 dk)

---

## 1. Normal (Temel) Puanlar — Toplam 100 Puan

### A. Benzerlik ve Gerçekçilik — **40 Puan** *(En Kritik Kriter)*
Gizli test setindeki zorunlu **Kişi 1** üzerinden değerlendirilir. 5 alt maddenin her biri jüri tarafından gözle **0–4** (Yok / Zayıf / Kabul edilebilir / İyi / Çok iyi) puanlanır *(madde başı 8 puan)*:

| Durum | Kod | Kriter | 4/4 (Tam Puan) İçin Beklenti |
| :---: | :---: | :--- | :--- |
| [ ] | **A1** | **Genel benzerlik, tanınırlık** | Kişi modelde ilk bakışta tanınıyor (ortalama/jenerik yüz değil). |
| [ ] | **A2** | **Ten dokusu gerçekçiliği** | Ten, kaş, göz, dudak kişinin kendi fotoğrafından gelmiş; dikiş izi, bulanıklık veya kayma yok. |
| [ ] | **A3** | **Burun profil uyumu (±90°)** | Burun kemeri, ucu ve açısı profil fotoğrafıyla birebir örtüşüyor. |
| [ ] | **A4** | **Burun ön ve alt görünüm uyumu** | Burun genişliği, kanatları ve delikleri kişinin burnuyla uyumlu (ortalama/orantısız değil). |
| [ ] | **A5** | **Model bütünlüğü** | Delik, kırık, sivri çıkıntı, artefakt yok; oranlar doğru. *(Ses kaydı uyarısı: Kafa sağa-sola döndüğünde **yassı kalmayacak**, tam 3D olacak.)* |

> **Not:** İsteğe bağlı verilen **±90° profil fotoğrafları** için arayüzde yükleme alanı açın ve pipeline'da kullanın; doğrudan ayrı bonus puanı yoktur ama **A3** puanını belirleyici biçimde yükseltir.

---

### B. Burun Düzenleme Araçları — **30 Puan** *(24 Temel + 6 Ek)*
Her araç için değerlendirme kriterleri: **çalışıyor mu, mm/derece birimi tutarlı mı, geçiş yumuşak mı (basamak/yırtılma/delik yok), sonuç simetrik ve anatomik mi, doku ve renk bozulmuyor mu?**

#### B1. 6 Temel Araç (Zorunlu / Must) — **24 Puan** *(~4 puan/araç)*

| Durum | # | Araç | Referans Görünüm | Birim & Aralık | Ne Değişir? |
| :---: | :-: | :--- | :--- | :--- | :--- |
| [ ] | 1 | **Burun sırtı kemeri** | Profil | `mm`, `−4 / +2` | Yandan bakınca görünen kemer azalır/artar |
| [ ] | 2 | **Burun ucu çıkıklığı** | Profil, alt | `mm`, `±4` | Burun ucu yüzden öne çıkar/geri gider |
| [ ] | 3 | **Burun ucu kalkıklığı** | Profil | `derece`, `±15` | Burun ucu kalkar/iner (burun–üst dudak açısı değişir) |
| [ ] | 4 | **Burun ucu genişliği** | Ön, alt | `mm`, `−3 / +1` | Yuvarlak/iri burun ucu incelir/genişler |
| [ ] | 5 | **Kanat tabanı genişliği** | Ön, alt | `mm`, `−4 / +2` | Burun kanatlarının yüze birleştiği genişlik |
| [ ] | 6 | **Burun sırtı genişliği** | Ön | `mm`, `±2` | Önden bakışta sırt çizgisinin genişliği |

#### B2. 6 Ek Araç (Nice to Have / F14) — **+6 Puan** *(~1 puan/araç)*

| Durum | # | Ek Araç | Referans Görünüm | Birim & Aralık | Ne Değişir? |
| :---: | :-: | :--- | :--- | :--- | :--- |
| [ ] | 7 | **Burun kökü** | Profil | `mm`, `±3` | Gözler arasındaki başlangıç noktasının yüksekliği |
| [ ] | 8 | **Burun uzunluğu** | Profil | `mm`, `±5` | Kökten uca burun uzunluğu |
| [ ] | 9 | **Delikler arası köprü** | Profil, alt | `mm`, `±3` | Burun delikleri arasındaki köprünün yandan görünürlüğü |
| [ ] | 10 | **Kanat açıklığı** | Alt, ön | `mm`, `±2` | Burun deliklerinin dışa açılması |
| [ ] | 11 | **Eğrilik düzeltme** | Ön | `%`, `0–100` | Eğri burnu yüzün orta çizgisine getirir *(simetri kuralı hariç)* |
| [ ] | 12 | **Uç üstü çukurluğu** | Profil, çapraz | `mm`, `±2` | Burun ucunun hemen üstündeki hafif çukurluk |

---

### C. Öncesi / Sonrası Karşılaştırma ve Arayüz — **20 Puan** *(Zorunlu + Ek Özellikler)*

#### C1. Zorunlu (Must) Özellikler
- [ ] **F1 — Fotoğraf yükleme:** 3 zorunlu fotoğraf için ayrı, etiketli yükleme alanı (ön, sağ çapraz ~45°, sol çapraz ~45°) ve örnek poz çizimi.
- [ ] **F2 — Kalite ve poz uyarısı:** Eksik veya uygunsuz fotoğrafta (bulanık, yüz bulunamadı, yanlış poz, kötü ışık vb.) teknik olmayan dilde anlaşılır uyarı.
- [ ] **F5 — 3D etkileşim:** Model fare veya dokunma ile döndürülebilir ve yakınlaştırılabilir.
- [ ] **Otomatik hizalama:** Model yüz noktalarına göre baş dik ve düz karşıya bakacak şekilde oturtulur.
- [ ] **F10 — 6 standart görünüm (tek tık):** Ön (`0°`), Sağ çapraz (`+45°`), Sağ profil (`+90°`), Sol çapraz (`−45°`), Sol profil (`−90°`), Alt (`alttan`) — sabit ve öncesi/sonrası aynı kamerayla çizilir.
- [ ] **F7 — Araca göre otomatik kamera açısı:** Araç seçilince kamera o aracın referans görünümüne kendiliğinden döner (örn. kemer → profil, kanat tabanı → alt).
- [ ] **F8 — Öncesi / sonrası yan yana görünüm:** Aynı kamerayla, açıkça etiketlenmiş ("Öncesi" / "Sonrası").
- [ ] **F9 — Öncesi / sonrası kaydırmalı (perde) görünüm:** Çizgi sürüklendikçe öncesi ile sonrası arasında geçiş.
- [ ] **F11 — Sıfırla ve Geri Al:** Değişiklikler sıfırlanabilir ve geri alınabilir (Reset & Undo).
- [ ] **F12 — Dışa aktarma:** Düzenlenmemiş dokulu model (`GLB` veya `OBJ + doku`) **ve** uygulanan değişikliklerin `JSON` listesi dışa aktarılabilir.

#### C2. Ek Puan / Nice to Have Özellikler
- [ ] **F15 — Ölçüm çizgileri:**
  - *Yandan:* Alın–burun açısı, burun–dudak açısı, burun ucunun öne çıkıklığı, burun uzunluğu.
  - *Önden:* Yüzün orta çizgisi ve genişlikler.
  - *Alttan:* Kanat tabanı ve delikler arası köprü.
- [ ] **F16 — mm Fark haritası:** Öncesi ile sonrası arasındaki farkın **mm cinsinden renkli ısı haritası** olarak her görünümde gösterilmesi.
- [ ] **F17 — Tek sayfa pafta çıktısı:** 6 görünümün öncesi/sonrası karşılaştırmasının tek sayfada **PNG veya PDF** olarak alınması.
- [ ] **F18 — Canlı süre & ilerleme göstergesi:** Yüklemeden modele geçen sürenin ekranda gösterilmesi.
- [ ] **F19 — Mobil uyumlu (Responsive) web arayüzü:** Raporda (s.3 & s.12) açıkça **ek puan** olarak belirtilmiştir.

---

### D. Sunum ve Teknik Derinlik — **10 Puan**
- [ ] **Anlatım netliği & Süre:** En fazla **5 dakika** sunum, **5–7 slayt** (`PDF` veya `PPTX`).
- [ ] **Yaklaşım gerekçesi:** Hangi modeli hangi adımda, neden kullandığınız; başka ne denediğiniz; hazır modelin üzerine kendiniz ne eklediğiniz.
- [ ] **Kişiye özgü burun & mm doğrulama:** Burnun ortalama değil kişinin burnu olmasını nasıl sağladığınız ve kaydırıcıdaki mm değerinin modelde doğru uygulandığını nasıl kontrol ettiğiniz.
- [ ] **Lisans beyanı (Zorunlu):** Kullanılan her model ve kütüphanenin lisansı sunumda belirtilmeli; **ticari kullanıma izin vermeyenler `README.md`'de ayrıca işaretlenmeli**.
- [ ] **Donanım beyanı (Zorunlu):** Kullanılan laptop GPU'ları / Colab Pro vb. donanım sunumda açıkça beyan edilmeli.
- [ ] **KVKK / Veri koruma:** Yüz fotoğraflarının paylaşılmadığı, internete yüklenmediği ve etkinlik sonunda silineceği.
- [ ] **Sınırlar & Geliştirme alanları:** Çözümün nerede yetersiz kaldığı ve daha fazla süre olsa ne geliştirileceği.
- [ ] **Demo & Teslim dosyaları:** Canlı çalıştırma + önerilen **2–3 dk yedek demo videosu**, erişilebilir **GitHub/GitLab repo linki**, eksiksiz **README.md** (kurulum, gereken donanım, lisanslar, mimari).

---

## 2. Ekstra (Bonus) Puanlar — Toplam +35 Puan *(100 Puanın Üzerine Eklenir)*

| Durum | Bonus Türü | Koşul | Puan | Kanıt / Açıklama |
| :---: | :--- | :--- | :---: | :--- |
| [ ] | **Hız Bonusu (Seviye 1)** | Kişi 1 süresi `< 5 dk` | **+5** | *(Kümülatif değil, ulaşılan en iyi basamak verilir)* |
| [ ] | **Hız Bonusu (Seviye 2)** | Kişi 1 süresi `< 3 dk` | **+10** | Yüklemeden düzenlenebilir model ekranda görünene kadar ölçülür |
| [ ] | **Hız Bonusu (Seviye 3 — HEDEF)** | **Kişi 1 süresi `< 1 dk`** | **+20** | **12:30–13:00 ekran kaydında sistem saati görünmeli; jüri süreyi kayıttan okur** |
| [ ] | **Video Bonusu (F13)** | Fotoğraflarla birlikte **5–10 sn kısa video** kullanımı | **+5** | Video kareleri/geometrisi model üretiminde aktif kullanılmalı |
| [ ] | **Ek Kişi 2 Bonusu** | Gizli test **Kişi 2** modeli `< 10 dk` ve en az "kabul edilebilir (2/4)" | **+5** | Dokulu model (`GLB`/`OBJ+doku`) ve değişiklik `JSON`'u yüklenmeli |
| [ ] | **Ek Kişi 3 Bonusu** | Gizli test **Kişi 3** modeli `< 10 dk` ve en az "kabul edilebilir (2/4)" | **+5** | Dokulu model (`GLB`/`OBJ+doku`) ve değişiklik `JSON`'u yüklenmeli |

---

## 3. Sıfır Puan / Elenme Riskleri (Kırmızı Çizgiler)

- **Kişi 1 > 10 dakika:** Kişi 1'in modeli 10 dakikada çıkmazsa **benzerlik puanı 0 sayılır ve takım puan alamaz.**
- **Dokusuz (gri) mesh veya 2D rötüş:** **A kriteri (40 puan) doğrudan 0 alır.**
- **Ücretli / kapalı 3D API kullanımı:** Ücretli, kapalı 3D üretim veya rekonstrüksiyon API'leri **kesinlikle yasaktır** *(açık kaynak modeller ve kodlama asistanları serbest)*.
- **Teslim saati & panel kilidi:** `12:30`'da kod dondurulur; `12:30–13:00` arası test üretimi yapılır ve **`13:00`'e kadar** `hackathon.prosicht.com`'a (6 karakterlik takım koduyla, dosya başı max `2 GB`, toplam max `6 GB`) yüklenir. Panel kapandıktan sonra dosya eklenemez veya silinemez.
- **Ekran kaydında saat olmaması:** Kayıtta saat görünmezse hız bonusu doğrulanamaz (Windows görev çubuğunda saniyeli saat + uygulama içi kronometre açık olmalı).

---

## 4. Özet Puan Tablosu

| Kategori | Puan |
| :--- | :---: |
| Zorunlu Çekirdek — A (40) + B-Temel (24) + C-Temel (~12) + D (10) | **~86** |
| Temel İçi Ek Özellikler — B-Ek 6 Araç (+6) + C-Ek Ölçüm / Fark Haritası / Pafta / Süre / Responsive (~+8) | **+14** *(100'e tamamlar)* |
| Bonuslar — Hız `< 1 dk` (+20) + Video (+5) + Kişi 2 (+5) + Kişi 3 (+5) | **+35** |
| **GENEL TOPLAM** | **135 Puan** |
