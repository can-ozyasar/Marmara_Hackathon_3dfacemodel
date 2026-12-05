# Kullanılan Modeller, Kütüphaneler ve Lisans Beyanı (Plan B)

> **Önemli:** Yarışma şartnamesi (§10.3) gereği ticari kullanıma izin vermeyen (Non-Commercial) tüm bileşenler **⚠️** ile açıkça işaretlenmiştir. Bu tablo teslim öncesi `README.md` ve sunuma aktarılacaktır.

| Bileşen | Kullanıldığı Aday | Görev | Lisans | Ticari Kullanım | Not / Commit |
|---|---|---|---|---|---|
| **Pixel3DMM** | B-P, B-V | UV + normal tahmini, FLAME oturtma | CC-BY-NC 4.0 | ⚠️ **Hayır (NC)** | Commit kurulumda yazılacak |
| **FLAME 2023 (no_jaw) & FLAME 2020** | B-P | Pixel3DMM ve MICA şablonu | FLAME Araştırma Lisansı | ⚠️ **Hayır (NC)** | Yeniden dağıtılmaz, kullanıcı indirir |
| **FLAME 2023 Open** | B-V (ve ortak ürün katmanı) | Tam kafa tamamlama, 5023 vertex şablon | CC-BY-4.0 | Evet (atıf zorunlu) | Plan A ile ortak şablon |
| **MICA** | B-P (opsiyonel, `ignore_mica=True` ile kapalı) | Kimlik önseli | Araştırma Lisansı | ⚠️ **Hayır (NC)** | Kişiye özgü burun için kapalı |
| **VGGT-1B ağırlıkları** | B-V | Çoklu görüş kamera + 3D nokta haritası | CC-BY-NC-4.0 (orijinal) | ⚠️ **Hayır (NC)** | `VGGT-1B-Commercial` onayı gelirse güncellenecek |
| **VGGTFace kodu** | B-V | Topolojiye duyarlı demet ayarlaması (TopBA) | MIT (değiştirildi: `core_b/patches/`) | ⚠️ **Zincir NC** | Pixel3DMM UV + VGGT ağırlığı sebebiyle fiilen NC |
| **nvdiffrast** | B-P, B-V | Diferansiyel rasterleştirme | NVIDIA Source Code License | ⚠️ **Hayır (NC)** | Araştırma / ticari olmayan |
| **PyTorch3D** | B-P, B-V | 3D işlemler, en yakın komşu | BSD-3-Clause | Evet | — |
| **PIPNet** | B-P | Yüz landmark tespiti | MIT | Evet | — |
| **facer / pyfacer (FaRL)** | B-P, B-V | Yüz bölütleme maskeleri | MIT (kod) / ağırlık kontrol edilecek | Kontrol edilecek | Kurulumda kesinleştirilecek |
| **MediaPipe Face Landmarker** | Ortak (`frames.py`, kalite, PnP yedek) | 478 yüz noktası, yaw kestirimi | Apache 2.0 | Evet | — |
| **OpenCV, NumPy, SciPy, PyTorch, trimesh, open3d, pycolmap, largesteps, scikit-learn, FastAPI** | B-P, B-V, Ortak | Altyapı ve geometri | Apache / BSD / MIT | Evet | Sürümler `requirements-b.txt`'de |
| **cloudflared** | Sunum katmanı | Colab sunucu tüneli | Apache 2.0 | Evet | — |
