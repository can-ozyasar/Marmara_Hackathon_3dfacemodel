# Burun3D — Fotoğraftan 3D Kafa Rekonstrüksiyonu ve Rinoplasti Simülasyonu

> **Derece:** Marmara Üniversitesi 24 Saatlik Yapay Zekâ Hackathonu — **3.'lük** (Aralık 2026)  
> **Aktif Kod Dalı:** Tüm çalışan sistem (`core_b`, `product`, `web`, testler ve teknik dokümantasyon) [**`core-b`**](https://github.com/can-ozyasar/Marmara_Hackathon_3dfacemodel/tree/core-b) dalında yer almaktadır.

**Burun3D**, telefonla çekilen 3–6 fotoğraftan (HEIC ve 200 MP dahil) **1 dakikanın altında** gerçek milimetrik ölçekli, 360° tam kafalı 3D model üreten ve tarayıcıda **60 FPS** rinoplasti ön izlemesi sunan uçtan uca bir sistemdir.

## Öne Çıkan Mühendislik Sonuçları

- **Sıcak GPU İşçisi (`<1 dk` Tesla T4):** `VGGT-1B`, `Pixel3DMM UV`, `RetinaFace/FaRL` ve `pycolmap TopBA` (`0,2968 px` hata) bileşenlerini bellekte tutan kalıcı `:8001` işçisi ile toplam üretim süresi `129,1 sn`'den **`40,1–58,0 sn`** bandına indirildi (`<14,5 GB` tepe VRAM, Plan B-V → B-P otomatik yedekleme).
- **Sıfır GAN/Difüzyon `2048×2048` Doku Pişirme:** Yalnızca kişinin kendi fotoğraflarından çoklu görüş projeksiyonu, arka yarımküre kamera filtresi, dış siluet erozyonu ve 5.023-vertex 3D harmonik difüzyon ile UV dikiş hatası **`27,5 → 0,89`** (`%96,8` azalma), GLB export süresi **`9,3 → 0,72 sn`**'ye düşürüldü.
- **FLAME 2023 Tam Kafa & İç Boşluk Koruması:** Ön yüz çıktısı **FLAME 2023 Open** (`5.023` vertex, `9.976` üçgen) topolojisine oturtuldu; göz yuvası (`192` v), burun deliği (`66` v) ve ağız içi (`147` v) olmak üzere `405` iç boşluk vertex'i maskelendi.
- **Tarayıcıda 60 FPS WebGL Rinoplasti Motoru:** İris/IPD metrik kalibrasyonu üzerine React 19 + Three.js ile 12 klinik araç, 6 antropometrik ölçüm, GLB/OBJ/JSON/6-görünüm dışa aktarımı, tek tıkla KVKK veri imhası ve **`62/62`** otomatik test (`11` pytest + `51` Vitest).

## Depo Yapısı

- [`core-b` dalı](https://github.com/can-ozyasar/Marmara_Hackathon_3dfacemodel/tree/core-b): Üretim backend (`product/`), 3D rekonstrüksiyon çekirdeği (`core_b/`), web editörü (`web/`) ve otomatik testler.
- `plan_a/` ve `plan_b/`: Hackathon başlangıç tasarım dokümanları, mimari sözleşmeler ve yarışma raporu (`Hackathon_3D_Burun_Yarisma_Raporu.pdf`).
