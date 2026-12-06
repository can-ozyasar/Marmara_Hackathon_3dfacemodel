"""B-V (VGGTFace) için zorunlu FLAME 2023 Open tam kafa tamamlama (`plan_b_pixel3dmm.md` §4.3).

Neden zorunlu?
- VGGTFace yalnızca ~5000 vertex'lik ön yüz parçası (`assets/flame_template.ply` -> 1->4 alt bölme)
  üretir; kafa arkası, kulaklar ve boyun yoktur.
- Yarışma şartnamesi A5 ("kafa dönünce yassı kalmayacak") ve ortak sözleşme tam 5023-vertex
  FLAME 2023 Open kafası ister.

Algoritma:
1. Bir kerelik deterministik eşleme: VGGTFace şablon üçgenleri üzerinde FLAME `face` maskesi
   vertex'leri için en yakın üçgen + barisentrik koordinatlar hesaplanır (Hausdorff > 1 mm ise
   önce Umeyama benzerlik hizalaması uygulanır).
2. Kişi başına uydurma: VGGTFace çıktısından barisentrik hedefler okunur → Umeyama benzerlik
   `(sigma, Q, T)` + regülarize FLAME şekil katsayıları `β` kapalı formda çözülür.
3. Dikişsiz harmanlama: `face` maskesi sınırından içeriye doğru ~12 mm bantta Dijkstra jeodezik
   mesafesi + `smoothstep` ile `p = w * p_vggt + (1 - w) * p_flame` harmanlanır.
4. Burun deliği koruması: `nostril` vertex'lerinde `w = 0` yapılarak burun deliği derinliği
   oturtulmuş FLAME'den korunur (A4).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from core_b.camera_utils import apply_similarity, fit_similarity_umeyama
from product.flame_io import FlameModel


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C1-sürekli Hermite smoothstep `[edge0, edge1] -> [0, 1]`."""
    denom = max(float(edge1 - edge0), 1e-12)
    t = np.clip((np.asarray(x, dtype=np.float64) - float(edge0)) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_edge_graph(verts: np.ndarray, faces: np.ndarray) -> List[List[Tuple[int, float]]]:
    """Mesh kenar grafını komşuluk listesi `(komşu_id, öklid_uzunluk_m)` olarak kurar."""
    n = verts.shape[0]
    adj: List[Dict[int, float]] = [dict() for _ in range(n)]
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)

    for a, b, c in f:
        for u, w in ((a, b), (b, c), (c, a)):
            if w not in adj[u]:
                dist = float(np.linalg.norm(v[u] - v[w]))
                adj[u][w] = dist
                adj[w][u] = dist

    return [list(d.items()) for d in adj]


def dijkstra_geodesic_distances(
    graph: Sequence[Sequence[Tuple[int, float]]],
    source_vertices: Iterable[int],
    *,
    max_dist: float = float("inf"),
) -> np.ndarray:
    """Çok kaynaklı Dijkstra ile kenar grafı üzerinde jeodezik mesafe (metre) hesaplar."""
    n = len(graph)
    dists = np.full(n, np.inf, dtype=np.float64)
    heap: List[Tuple[float, int]] = []
    for s in source_vertices:
        si = int(s)
        if 0 <= si < n and dists[si] > 0.0:
            dists[si] = 0.0
            heapq.heappush(heap, (0.0, si))

    while heap:
        d, u = heapq.heappop(heap)
        if d > dists[u] or d > max_dist:
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dists[v] and nd <= max_dist:
                dists[v] = nd
                heapq.heappush(heap, (nd, v))
    return dists


def _closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Tek bir 3D noktanın `(a, b, c)` üçgenindeki en yakın noktasını ve barisentrik `(u, v, w)` döner."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, np.array([1.0, 0.0, 0.0], dtype=np.float64)

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, np.array([0.0, 1.0, 0.0], dtype=np.float64)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab, np.array([1.0 - v, v, 0.0], dtype=np.float64)

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, np.array([0.0, 0.0, 1.0], dtype=np.float64)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac, np.array([1.0 - w, 0.0, w], dtype=np.float64)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), np.array([0.0, 1.0 - w, w], dtype=np.float64)

    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    return a + ab * v + ac * w, np.array([u, v, w], dtype=np.float64)


@dataclass
class BarycentricFaceMapping:
    """FLAME yüz vertex'lerinin kaynak (VGGTFace) üçgenleri üzerindeki sabit barisentrik haritası."""

    flame_vertex_indices: np.ndarray  # (M,) int32 — FLAME indeksleri
    src_face_indices: np.ndarray      # (M,) int32 — kaynak mesh üçgen indeksleri
    bary_coords: np.ndarray           # (M, 3) float64 — barisentrik ağırlıklar
    max_dist_mm: float
    mean_dist_mm: float

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            flame_vertex_indices=self.flame_vertex_indices,
            src_face_indices=self.src_face_indices,
            bary_coords=self.bary_coords,
            max_dist_mm=np.array(self.max_dist_mm, dtype=np.float64),
            mean_dist_mm=np.array(self.mean_dist_mm, dtype=np.float64),
        )
        return out

    @classmethod
    def load(cls, path: Path | str) -> "BarycentricFaceMapping":
        d = np.load(Path(path))
        return cls(
            flame_vertex_indices=d["flame_vertex_indices"].astype(np.int32),
            src_face_indices=d["src_face_indices"].astype(np.int32),
            bary_coords=d["bary_coords"].astype(np.float64),
            max_dist_mm=float(d["max_dist_mm"]),
            mean_dist_mm=float(d["mean_dist_mm"]),
        )


def build_barycentric_face_mapping(
    flame_verts: np.ndarray,
    face_vertex_indices: np.ndarray,
    src_template_verts: np.ndarray,
    src_template_faces: np.ndarray,
    *,
    max_match_dist_m: float = 0.005,
    top_k_triangles: int = 24,
) -> BarycentricFaceMapping:
    """Bir kerelik deterministik FLAME `face` -> kaynak şablon barisentrik eşlemesi üretir."""
    fv = np.asarray(flame_verts, dtype=np.float64)
    sv = np.asarray(src_template_verts, dtype=np.float64)
    sf = np.asarray(src_template_faces, dtype=np.int64)
    centroids = sv[sf].mean(axis=1)  # (Fs, 3)

    matched_flame: List[int] = []
    matched_face: List[int] = []
    matched_bary: List[np.ndarray] = []
    dists: List[float] = []

    k = min(int(top_k_triangles), sf.shape[0])
    for v_idx in np.asarray(face_vertex_indices, dtype=np.int64).reshape(-1):
        p = fv[v_idx]
        c_d2 = np.sum((centroids - p) ** 2, axis=1)
        cand_faces = np.argpartition(c_d2, k - 1)[:k]

        best_d2 = float("inf")
        best_fi = -1
        best_bary = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        for fi in cand_faces:
            a, b, c = sv[sf[fi, 0]], sv[sf[fi, 1]], sv[sf[fi, 2]]
            cp, bary = _closest_point_on_triangle(p, a, b, c)
            d2 = float(np.sum((cp - p) ** 2))
            if d2 < best_d2:
                best_d2 = d2
                best_fi = int(fi)
                best_bary = bary

        dist = float(np.sqrt(best_d2))
        if dist <= max_match_dist_m:
            matched_flame.append(int(v_idx))
            matched_face.append(best_fi)
            matched_bary.append(best_bary)
            dists.append(dist)

    if len(matched_flame) < 100:
        raise RuntimeError(
            f"Yetersiz şablon eşleşmesi: yalnızca {len(matched_flame)} vertex eşleşti "
            f"(max_match_dist_m={max_match_dist_m}). Şablon hizalamasını kontrol edin!"
        )

    dists_mm = np.asarray(dists, dtype=np.float64) * 1000.0
    return BarycentricFaceMapping(
        flame_vertex_indices=np.asarray(matched_flame, dtype=np.int32),
        src_face_indices=np.asarray(matched_face, dtype=np.int32),
        bary_coords=np.asarray(matched_bary, dtype=np.float64),
        max_dist_mm=float(dists_mm.max()),
        mean_dist_mm=float(dists_mm.mean()),
    )


def build_uv_barycentric_face_mapping(
    flame_model: FlameModel,
    face_vertex_indices: np.ndarray,
    src_uvs: np.ndarray,
    src_template_verts: np.ndarray,
    src_template_faces: np.ndarray,
    *,
    max_uv_dist: float = 0.015,
    top_k_triangles: int = 32,
) -> BarycentricFaceMapping:
    """2D FLAME UV uzayında dönme/ölçekten tamamen bağımsız kesin barisentrik eşleme üretir.

    `src_uvs` (N_src, 2) için hem `(u, v)` hem `(u, 1 - v)` yönünü dener ve
    3D Umeyama şablon hatası daha düşük olan (doğru yönelimli) eşlemeyi otomatik seçer.
    """
    if flame_model.vt is None or flame_model.ft is None:
        raise ValueError("UV eşlemesi için FlameModel üzerinde vt/ft yüklü olmalı")

    # Her FLAME vertex'i için ortalama UV (yüz içinde UV dikişi yok)
    v_uv = np.zeros((flame_model.v_template.shape[0], 2), dtype=np.float64)
    v_cnt = np.zeros(flame_model.v_template.shape[0], dtype=np.int32)
    f_arr = flame_model.faces.astype(np.int64)
    ft_arr = flame_model.ft.astype(np.int64)
    vt_arr = flame_model.vt.astype(np.float64)
    for c in range(3):
        np.add.at(v_uv, f_arr[:, c], vt_arr[ft_arr[:, c]])
        np.add.at(v_cnt, f_arr[:, c], 1)
    v_uv /= np.maximum(v_cnt[:, None], 1)

    f_idx = np.asarray(face_vertex_indices, dtype=np.int64).reshape(-1)
    sf = np.asarray(src_template_faces, dtype=np.int64)
    sv = np.asarray(src_template_verts, dtype=np.float64)
    fv = flame_model.v_template.astype(np.float64)

    uv_raw = np.asarray(src_uvs, dtype=np.float64)
    candidates: List[Tuple[float, BarycentricFaceMapping]] = []

    for flip_v in (False, True):
        uv_try = uv_raw.copy()
        if flip_v:
            uv_try[:, 1] = 1.0 - uv_try[:, 1]

        uv3_src = np.column_stack([uv_try, np.zeros(len(uv_try), dtype=np.float64)])
        uv3_fl = np.column_stack([v_uv, np.zeros(len(v_uv), dtype=np.float64)])
        centroids = uv3_src[sf].mean(axis=1)

        m_fl: List[int] = []
        m_fi: List[int] = []
        m_bary: List[np.ndarray] = []
        k = min(int(top_k_triangles), sf.shape[0])

        for vi in f_idx:
            p = uv3_fl[vi]
            c_d2 = np.sum((centroids - p) ** 2, axis=1)
            cand_f = np.argpartition(c_d2, k - 1)[:k]
            best_d2 = float("inf")
            best_fi = -1
            best_b = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            for fi in cand_f:
                a, b, c = uv3_src[sf[fi, 0]], uv3_src[sf[fi, 1]], uv3_src[sf[fi, 2]]
                cp, bary = _closest_point_on_triangle(p, a, b, c)
                d2 = float(np.sum((cp - p) ** 2))
                if d2 < best_d2:
                    best_d2 = d2
                    best_fi = int(fi)
                    best_b = bary
            if np.sqrt(best_d2) <= max_uv_dist:
                m_fl.append(int(vi))
                m_fi.append(best_fi)
                m_bary.append(best_b)

        if len(m_fl) < 100:
            continue

        fl_arr = np.asarray(m_fl, dtype=np.int32)
        fi_arr = np.asarray(m_fi, dtype=np.int32)
        b_arr = np.asarray(m_bary, dtype=np.float64)

        # 3D Umeyama şablon hatasıyla doğru UV yönelimini doğrula
        tri_sv = sv[sf[fi_arr]]
        mapped_sv = np.einsum("mi,mij->mj", b_arr, tri_sv)
        sig, Q, T = fit_similarity_umeyama(mapped_sv, fv[fl_arr])
        aligned = apply_similarity(mapped_sv, sig, Q, T)
        err_mm = np.linalg.norm(aligned - fv[fl_arr], axis=1) * 1000.0
        mean_err = float(err_mm.mean())
        candidates.append(
            (
                mean_err,
                BarycentricFaceMapping(
                    flame_vertex_indices=fl_arr,
                    src_face_indices=fi_arr,
                    bary_coords=b_arr,
                    max_dist_mm=float(err_mm.max()),
                    mean_dist_mm=mean_err,
                ),
            )
        )

    if not candidates:
        raise RuntimeError("UV uzayında yeterli FLAME <-> VGGTFace eşleşmesi kurulamadı!")

    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def compute_face_blend_weights(
    flame_model: FlameModel,
    matched_flame_indices: np.ndarray,
    *,
    blend_band_m: float = 0.014,
    nostril_vertex_indices: Optional[Sequence[int]] = None,
    nostril_fade_m: float = 0.004,
) -> np.ndarray:
    """`face` maskesi içinde 1, sınırında `blend_band_m` (~14 mm) smoothstep ile 0'a inen ağırlıklar.

    `nostril_vertex_indices` verilirse burun deliği iç bölgesinde `w = 0` uygulanarak
    delik derinliği oturtulmuş FLAME'den korunur.
    """
    n = flame_model.v_template.shape[0]
    inside = np.zeros(n, dtype=bool)
    inside[np.asarray(matched_flame_indices, dtype=np.int64)] = True

    # Sınır vertex'leri: içeride olup dışarıda en az bir komşusu olanlar
    graph = build_edge_graph(flame_model.v_template, flame_model.faces)
    boundary = [i for i in range(n) if inside[i] and any(not inside[nb] for nb, _ in graph[i])]

    weights = np.zeros(n, dtype=np.float64)
    if not boundary:
        weights[inside] = 1.0
    else:
        d_boundary = dijkstra_geodesic_distances(graph, boundary, max_dist=blend_band_m * 1.5)
        weights[inside] = smoothstep(0.0, blend_band_m, d_boundary[inside])

    if nostril_vertex_indices:
        nostril_arr = np.asarray(list(nostril_vertex_indices), dtype=np.int64)
        d_nostril = dijkstra_geodesic_distances(graph, nostril_arr, max_dist=nostril_fade_m * 1.5)
        nostril_keep = smoothstep(0.0, nostril_fade_m, d_nostril)
        nostril_keep[nostril_arr] = 0.0
        weights *= nostril_keep

    return weights.astype(np.float32)


@dataclass
class HeadCompletionResult:
    verts: np.ndarray       # (5023, 3) float32 FLAME kanonik, METRE
    faces: np.ndarray       # (9976, 3) int32
    sigma: float            # VGGTFace -> FLAME benzerlik ölçeği
    Q: np.ndarray           # (3, 3) dönüş matrisi (SO(3))
    T: np.ndarray           # (3,) öteleme
    betas: np.ndarray       # (n_betas,) FLAME şekil katsayıları
    interior_mean_err_mm: float
    blend_weights: np.ndarray  # (5023,) float32


def complete_head_from_face_mesh(
    flame_model: FlameModel,
    src_verts: np.ndarray,
    src_faces: np.ndarray,
    mapping: BarycentricFaceMapping,
    *,
    blend_band_m: float = 0.014,
    n_betas: int = 100,
    reg_lambda: float = 2e-4,
    nostril_vertex_indices: Optional[Sequence[int]] = None,
    base_head_verts: Optional[np.ndarray] = None,
) -> HeadCompletionResult:
    """VGGTFace yüz parçasını dikişsiz, kapalı tam 5023-vertex FLAME kafasına tamamlar.

    `base_head_verts` (opsiyonel): 02:00 hibrit seçeneğinde boş FLAME yerine Plan A'nın
    siluet+iris ile oturtulmuş tam kafası verilebilir.
    """
    sv = np.asarray(src_verts, dtype=np.float64)
    sf = np.asarray(src_faces, dtype=np.int64)

    # 1. Barisentrik eşleme ile kaynak yüz üzerindeki hedef noktaları oku
    tri_v = sv[sf[mapping.src_face_indices]]  # (M, 3, 3)
    src_targets = np.einsum("mi,mij->mj", mapping.bary_coords, tri_v)  # (M, 3)

    # 2. İlk Umeyama benzerlik hizalaması (şablon yüzüne)
    ref_verts = (
        np.asarray(base_head_verts, dtype=np.float64)
        if base_head_verts is not None
        else flame_model.v_template.astype(np.float64)
    )
    sigma, Q, T = fit_similarity_umeyama(src_targets, ref_verts[mapping.flame_vertex_indices])
    aligned_targets = apply_similarity(src_targets, sigma, Q, T)

    # 3. 2 iterasyonlu ortak (Umeyama + FLAME β) iyileştirme
    if base_head_verts is not None:
        betas = np.zeros(n_betas, dtype=np.float32)
        flame_fitted = ref_verts.astype(np.float32)
    else:
        betas, flame_fitted = flame_model.fit_shape_to_targets(
            mapping.flame_vertex_indices,
            aligned_targets,
            n_betas=n_betas,
            reg_lambda=reg_lambda,
        )
        # İkinci geçiş: oturtulmuş kafaya göre benzerliği ince ayarla
        sigma, Q, T = fit_similarity_umeyama(src_targets, flame_fitted[mapping.flame_vertex_indices])
        aligned_targets = apply_similarity(src_targets, sigma, Q, T)
        betas, flame_fitted = flame_model.fit_shape_to_targets(
            mapping.flame_vertex_indices,
            aligned_targets,
            n_betas=n_betas,
            reg_lambda=reg_lambda,
        )

    # 4. Jeodezik smoothstep ile dikişsiz yüz harmanlama + iç boşluk (göz yuvası, burun deliği
    #    tüpü, ağız içi) koruması: VGGTFace ön-yüz şablonu düz olduğu için bu 3 kapalı iç boşluk
    #    FLAME'in oturtulmuş anatomik derinliğinde (`w = 0`, 3-4 mm yumuşak geçiş) kalmalıdır;
    #    böylece göz küresini delen yay, burun deliği içindeki deri tıkacı ve dudak içi katlanması
    #    dış yüz/burun/dudak şekline hiç dokunmadan tamamen engellenir.
    from product.texture_bake import compute_vertex_normals

    v_tmpl = flame_model.v_template.astype(np.float64)
    n_tmpl = compute_vertex_normals(v_tmpl, flame_model.faces).astype(np.float64)

    eb_all_idx = np.union1d(
        flame_model.masks.get("left_eyeball", np.empty(0, dtype=np.int64)),
        flame_model.masks.get("right_eyeball", np.empty(0, dtype=np.int64)),
    ).astype(np.int64)
    eb_set = set(int(i) for i in eb_all_idx)
    non_eb = np.array([i for i in range(v_tmpl.shape[0]) if i not in eb_set], dtype=np.int64)

    # 4a. Göz küresi içi soket cebi (eyeball küresinin içinde kalan 192 iç vertex)
    eye_bag_list: List[int] = []
    for side in ("left", "right"):
        eb = flame_model.masks.get(f"{side}_eyeball")
        if eb is not None and len(eb) > 0:
            eb_pts = v_tmpl[eb]
            eb_c = eb_pts.mean(axis=0)
            eb_r = float(np.linalg.norm(eb_pts - eb_c, axis=1).mean())
            d_eb = np.linalg.norm(v_tmpl[non_eb] - eb_c, axis=1)
            eye_bag_list.extend(non_eb[d_eb < eb_r + 0.0005].tolist())

    # 4b. Burun deliği iç tüpü (nostril tavanı/iç duvarı: dış burun ucuna ve kanatlara dokunmaz!)
    auto_nostril: List[int] = []
    nose_arr = flame_model.masks.get("nose")
    if nose_arr is not None and len(nose_arr) > 0:
        nv = v_tmpl[nose_arr]
        nn = n_tmpl[nose_arr]
        n_int = nose_arr[
            (nv[:, 1] > -0.032)
            & (nv[:, 1] < -0.012)
            & (np.abs(nv[:, 0]) > 0.003)
            & (np.abs(nv[:, 0]) < 0.018)
            & (nv[:, 2] > 0.050)
            & (nv[:, 2] < 0.070)
            & (nn[:, 1] < -0.45)
        ]
        auto_nostril.extend(int(i) for i in n_int)
    if nostril_vertex_indices:
        auto_nostril.extend(int(i) for i in nostril_vertex_indices)

    # 4c. Kapalı ağız içi çukuru (dış dudaklara dokunmaz, yalnızca içeri katlanan ağız cebi)
    inner_mouth = [
        int(i)
        for i in non_eb
        if (-0.075 < v_tmpl[i, 1] < -0.032)
        and (abs(v_tmpl[i, 0]) < 0.035)
        and (0.010 < v_tmpl[i, 2] < 0.056)
        and (n_tmpl[i, 2] < 0.25)
    ]

    cavity_seeds = sorted(set(eye_bag_list) | set(auto_nostril) | set(inner_mouth))

    w = compute_face_blend_weights(
        flame_model,
        mapping.flame_vertex_indices,
        blend_band_m=blend_band_m,
        nostril_vertex_indices=cavity_seeds if cavity_seeds else None,
        nostril_fade_m=0.0035,
    )

    # Göz küreleri (left_eyeball / right_eyeball) FLAME'in iç küresel geometrisinde kalmalı
    for eye_key in ("left_eyeball", "right_eyeball"):
        if eye_key in flame_model.masks:
            w[flame_model.masks[eye_key]] = 0.0

    completed = flame_fitted.astype(np.float64).copy()
    idx = mapping.flame_vertex_indices
    wm = w[idx, None].astype(np.float64)
    completed[idx] = wm * aligned_targets + (1.0 - wm) * completed[idx]

    # Tekil aykırı nokta / iğne (spike) koruması: gerçek burun kemeri 50+ komşu vertex'i
    # yumuşakça birlikte taşır (komşu farkı <1 mm); BA'dan kaçan 1-2 aykırı nokta ise
    # komşularından >3 mm fırlar. Bu filtre gerçek buruna dokunmadan iğneleri tamamen siler!
    graph = build_edge_graph(flame_model.v_template, flame_model.faces)
    eyeball_set = set(int(i) for i in flame_model.masks.get("left_eyeball", [])) | set(
        int(i) for i in flame_model.masks.get("right_eyeball", [])
    )
    disp = completed - flame_fitted.astype(np.float64)
    # Aşırı tekil sapma tavanı (16 mm)
    disp_norm = np.linalg.norm(disp, axis=1)
    too_far = disp_norm > 0.016
    if np.any(too_far):
        disp[too_far] *= (0.016 / disp_norm[too_far])[:, None]
    # 2 geçişli 1-halka komşu medyanı aykırı diken temizliği
    face_active = [int(u) for u in idx if int(u) not in eyeball_set and w[int(u)] > 0.01]
    for _ in range(2):
        disp_next = disp.copy()
        for u in face_active:
            nbs = [nb for nb, _ in graph[u] if nb not in eyeball_set]
            if len(nbs) < 3:
                continue
            med_d = np.median(disp[nbs], axis=0)
            jump = float(np.linalg.norm(disp[u] - med_d))
            if jump > 0.003:
                disp_next[u] = med_d
        disp = disp_next
    completed = flame_fitted.astype(np.float64) + disp

    # Sınır geçiş bandında (0 < w < 0.95) ve göz kapağı kenarında 1 mikro-Laplacian yumuşatma
    # (burun maskesi w≈1 olduğu için burun keskinliğine dokunulmaz!)
    nose_set = set(int(i) for i in flame_model.masks.get("nose", []))
    eye_rim_set = set(int(i) for i in flame_model.masks.get("eye_region", [])) - eyeball_set
    smooth_targets = [
        u
        for u in range(completed.shape[0])
        if (0.0 < w[u] < 0.95 or u in eye_rim_set) and u not in nose_set and u not in eyeball_set
    ]
    if smooth_targets:
        comp_next = completed.copy()
        for u in smooth_targets:
            nbs = [nb for nb, _ in graph[u] if nb not in eyeball_set]
            if nbs:
                avg = completed[nbs].mean(axis=0)
                comp_next[u] = 0.80 * completed[u] + 0.20 * avg
        completed = comp_next

    # Kabul metriği: iç yüz bölgesinde (w > 0.99, göz kenarı hariç) VGGTFace yüzeyine ortalama uzaklık (< 0.5 mm olmalı)
    not_eye_rim = np.array([int(vi) not in eye_rim_set for vi in idx], dtype=bool)
    interior = (w[idx] > 0.99) & not_eye_rim
    if np.any(interior):
        err_mm = float(
            np.mean(np.linalg.norm(completed[idx[interior]] - aligned_targets[interior], axis=1)) * 1000.0
        )
    else:
        err_mm = 0.0

    return HeadCompletionResult(
        verts=completed.astype(np.float32),
        faces=flame_model.faces.astype(np.int32),
        sigma=float(sigma),
        Q=Q.astype(np.float64),
        T=T.astype(np.float64),
        betas=betas,
        interior_mean_err_mm=err_mm,
        blend_weights=w,
    )
