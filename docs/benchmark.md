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
| B-V | Kaggle T4 | 12 (5 foto + 7 video) | ~65 s (soğuk, kalıcı işçi öncesi) | 51.7 s (soğuk) | 45.8 s (soğuk; BA 3.07s + LargeSteps 1.6s) | 3.7 s (mapping dahil) | 25.4 s (1024²) | — | **129.1 s (soğuk)** | <14.5 GB | `ok=true`, `0.2968 px` BA, `0.004 mm` iç hata, `%55.7` kapsama |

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
