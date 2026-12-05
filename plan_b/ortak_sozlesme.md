# Ortak sözleşme ve ürün katmanı (Plan A ile Plan B arasında)

> Plan A dosyasından alınan, Plan B'nin bilmesi gereken ortak kısımlar. Ürün katmanını (doku, araçlar, arayüz, sunucu) Plan A ekibi yazar; Plan B çekirdeği bu sözleşmeye uyar.
> Bölüm numaraları Plan A dosyasındakiyle aynı bırakıldı. Plan A'nın kendi dosyasına yapılan atıflar (§1, §3, §6, §8 vb.) bu dosyada yok; gerekirse A ekibine sorulur.

## Girdi düzeltme ve odak (Plan A §3, adım 0 ve 3)

0. **Girdi düzeltme (`product/inputs.py`, iki çekirdek için ortak):**
   - Telefon fotoğrafının EXIF yönü uygulanır (`ImageOps.exif_transpose`). Yapılmazsa yan yatmış görüntü işlenir.
   - HEIC/HEIF (iPhone) `pillow-heif` ile açılır.
   - Hepsi PNG olarak `out/<kisi_id>/inputs/` altına yazılır. Adlar sıralamayı belirler: `00_on.png`, `01_sag45.png`, `02_sol45.png`, `03_sag90.png`, `04_sol90.png`, video kareleri `10_f00.png` …
   - Video OpenCV ile okunur (döndürme meta verisi OpenCV'de otomatik uygulanır; ilk videoda kontrol edilir). Kare seçimi `product/frames.py`'de (§5).
3. **Başlatma:** landmark'lardan kapalı formda kafa pozu (Procrustes/PnP) ve odak.
   - **Odak:** EXIF'te 35 mm eşdeğer odak varsa `fx = f35 / 36 × max(W, H)`. Yoksa telefon ana kamerası varsayılır (f35 ≈ 26 mm).
   - Aynı telefondan gelen fotoğraflarda odak ortak tutulur ve önselle birlikte optimize edilir.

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


---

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

