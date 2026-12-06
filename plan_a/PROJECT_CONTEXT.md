# PROJECT_CONTEXT (AI'ya her oturumda verilen tek sayfa)

**Hedef:** 3 fotoğraftan (ön, sağ 45°, sol 45°; isteğe bağlı ±90° ve video) kişiye özgü, dokulu, tam 3D kafa; burun tarayıcıda 12 araçla mm/° hassasiyetinde düzenlenir; GLB + değişiklik JSON'u dışa aktarılır.

**Yasaklar:** 2D rötuş, dokusuz (gri) mesh, ücretli API, yüz fotoğrafını repoya koymak.

**Hız hedefi:** yüklemeden düzenlenebilir modele < 1 dk (+20 puan). Kırmızı çizgi: Kişi 1 ≤ 10 dk.

**Birimler:** model metre; kaydırıcılar mm, derece, yüzde. Ölçek iris çapıyla (11,7 mm) gerçek mm'ye bağlanır.
**Eksenler:** x kişinin solu, y yukarı, z yüzün baktığı yön (FLAME kanonik = glTF). **Kamera:** OpenCV (x sağ, y aşağı, z ileri), dünya→kamera.
**Yaw:** kişi kendi sağına dönünce pozitif.

**Donanım:** RTX 3070 Laptop 8 GB ×2 (Plan A), Windows, Python 3.11, PyTorch cu126.

**Yapı:** `core_a/fit.py` (oturtma) · `product/` (girdi, kalite, maskeler, doku, GLB, sunucu) · `assets/tools.json` (araçlar, veri) · `web/` (Three.js) · `tests/` (pytest) · `web/tests/` (vitest).

**Mevcut durum:** L0+L1 kodu yazıldı; geliştirme modeliyle (MediaPipe yüzü) testler. FLAME dosyaları bekleniyor → `tools/convert_flame.py`.
