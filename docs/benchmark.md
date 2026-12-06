# Performans ve VRAM Kıyaslama Tablosu (`docs/benchmark.md`)

Tüm süreler saniye (`s`), bellek değerleri `GB` cinsindendir. Hız bonusu ölçütü: **yükleme bittiği andan (`upload_done`) düzenlenebilir dokulu model tarayıcıda görünene kadar** geçen toplam süre (tünel ağı dahil).

## 1. Aşama Bazlı Çekirdek Süreleri

| Aday | Makine / GPU | Görüş Sayısı | Model Yükleme (Soğuk) | Ön İşleme (facer / PIPNet / UV) | Geometri (track / VGGT+TopBA) | Tam Kafa & Kamera Dönüşümü | Doku + GLB | Tünel Ağ Süresi | **Toplam (Sıcak)** | Tepe VRAM | Not |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B-P | Colab A100 | — | — | — | — | — | — | — | — | — | *Ölçülecek (B-L0)* |
| B-P | Colab L4 | — | — | — | — | — | — | — | — | — | *Ölçülecek* |
| B-P | Kaggle T4 | — | — | — | — | — | — | — | — | — | *Ölçülecek* |
| B-V | Colab A100 | — | — | — | — | — | — | — | — | — | *Ölçülecek (B-V0)* |
| B-V | Colab L4 | — | — | — | — | — | — | — | — | — | *Ölçülecek* |
| B-V (V1 soğuk) | Kaggle T4 | 12 (5 foto + 7 video) | ~65 s (soğuk, kalıcı işçi öncesi) | 51.7 s (soğuk) | 45.8 s (soğuk; BA 3.07s + LargeSteps 1.6s) | 3.7 s (mapping dahil) | 25.4 s (1024²) | — | **129.1 s (soğuk)** | <14.5 GB | `ok=true`, `0.2968 px` BA, `0.004 mm` iç hata, `%55.7` kapsama |
| B-V (V4.1 sıcak) | Kaggle T4 | 10 (`sonfotolar_kisi1`) | 28.1 s (1 kez) | *(çekirdek içinde)* | **23.69 s** (uçtan uca sıcak çekirdek) | *(dahil)* | 33.59 s (2048²) + 0.75 s GLB | — | **58.04 s (< 1 dk ✅)** | <14.5 GB | `persistent`, 4.8 MB GLB, dikiş `0.89` |
| B-V (V4.1 sıcak) | Kaggle T4 | 10 (`sonfotolar_kisi2`) | 28.1 s (1 kez) | *(çekirdek içinde)* | **22.11 s** (uçtan uca sıcak çekirdek) | *(dahil)* | 35.00 s (2048²) + 0.72 s GLB | — | **57.83 s (< 1 dk ✅)** | <14.5 GB | `persistent`, 5.1 MB GLB |
| B-V (V4.1 sıcak) | Kaggle T4 | 10 (`sonfotolar_kisi3`) | 28.1 s (1 kez) | *(çekirdek içinde)* | **21.84 s** (uçtan uca sıcak çekirdek) | *(dahil)* | 34.86 s (2048²) + 0.74 s GLB | — | **57.44 s (< 1 dk ✅)** | <14.5 GB | `persistent`, 5.1 MB GLB (+20 hız bonusu bandı!) |
| B-V (V4.1 sıcak) | Kaggle T4 | 5 (`samsung_kisi0`) | 28.0 s (1 kez) | *(ilk CUDA ısınma)* | 53.66 s (ilk çağrı) | *(dahil)* | 22.11 s (2048²) + 0.67 s GLB | — | **76.45 s** | <14.5 GB | `persistent`, 4.29 MB GLB |

## 2. Tünel ve Ağ Ölçümleri (Test Günü Provası)

| Bağlantı | Fotoğraf Yükleme (MB / s) | GLB İndirme (MB / s) | Toplam Ağ Ek Yükü | Tarih |
|---|---|---|---|---|
| Salon Wi-Fi | — | — | — | — |
| Telefon Hotspot | — | — | — | — |

## 3. Colab İşlem Birimi Takibi

| Saat | Kalan Birim | Çalışma Zamanı | Not |
|---|---:|---|---|
| Başlangıç | — | — | *İlk kontrol yazılacak* |
| 02:00 | — | — | *< 45 ise tarama Kaggle'a kayar* |
| 10:30 Prova | — | — | *≥ 30 birim zorunlu* |
