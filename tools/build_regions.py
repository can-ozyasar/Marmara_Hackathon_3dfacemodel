"""FLAME 2023 Open şablonunda anatomik noktalar, ayna haritası ve 12 aracın bölge ağırlıkları.

Bir kez çalıştırılır ve şu 4 dosyayı `assets/template/` altına yazar:
- `anchors.json`   : Tüm anatomik burun/yüz noktaları + `nostril` bölge indeksleri
- `mirror.json`    : 5023 vertex için x-ekseni ayna eşleri (`deviation` aracı için)
- `regions.json`   : 12 burun aracı için seyrek `(indices, weights)` jeodezik+smoothstep ağırlıkları
- `split_map.json` : 5118 UV-dikişli vertex → 5023 FLAME vertex eşlemesi

Kullanım:
    PYTHONPATH=. python3 tools/build_regions.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core_b.complete_head import build_edge_graph, dijkstra_geodesic_distances, smoothstep
from product.flame_io import FlameModel, build_uv_seam_split_table

REPO_ROOT = Path(__file__).resolve().parent.parent


def compute_mirror_indices(verts: np.ndarray) -> np.ndarray:
    """Her vertex için x-yansımasına en yakın şablon vertex indeksini bulur."""
    v = np.asarray(verts, dtype=np.float64)
    # FLAME şablonunun hafif x-merkez kaymasını (~0.3 mm) dikkate alarak yansıt
    x_mid = float(np.median(v[:, 0]))
    mirrored = v.copy()
    mirrored[:, 0] = 2.0 * x_mid - v[:, 0]

    # Vektörel en yakın komşu (5023x5023 ~ 25M çift -> parça parça hızlı)
    n = v.shape[0]
    mirror_idx = np.empty(n, dtype=np.int32)
    chunk = 512
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        diff = mirrored[start:end, None, :] - v[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        mirror_idx[start:end] = np.argmin(d2, axis=1).astype(np.int32)
    return mirror_idx


def _nearest_in_set(verts: np.ndarray, subset: np.ndarray, target_mm: Tuple[float, float, float]) -> int:
    t = np.asarray(target_mm, dtype=np.float64) / 1000.0
    sub = np.asarray(subset, dtype=np.int64)
    d2 = np.sum((verts[sub].astype(np.float64) - t[None, :]) ** 2, axis=1)
    return int(sub[int(np.argmin(d2))])


def build_anatomical_anchors(fm: FlameModel, mirror_idx: np.ndarray) -> Dict[str, object]:
    """FLAME 2023 Open şablonu üzerinde anatomik noktaları ve `nostril` bölgesini belirler.

    Not: FLAME koordinatında +x kişinin SOL tarafı (ekranda sağ), -x kişinin SAĞ tarafı.
    L/R çiftleri `mirror_idx` ile birebir simetrik eşlenir.
    """
    V = fm.v_template.astype(np.float64)
    all_idx = np.arange(V.shape[0], dtype=np.int64)
    nose = np.sort(np.unique(fm.masks["nose"]))
    eyes = np.sort(np.unique(fm.masks["eye_region"]))
    lips = np.sort(np.unique(fm.masks["lips"]))

    # Orta hat noktaları (gerçek FLAME profil doğrulamasından)
    nasion = _nearest_in_set(V, nose, (0.5, 22.0, 53.1))
    rhinion = _nearest_in_set(V, nose, (0.5, 5.6, 66.1))
    supratip = _nearest_in_set(V, nose, (0.6, -6.3, 74.5))
    pronasale = int(nose[int(np.argmax(V[nose, 2]))])  # en öndeki uç noktası
    columella_mid = _nearest_in_set(V, nose, (0.2, -19.3, 67.0))
    subnasale = _nearest_in_set(V, nose, (0.1, -22.4, 60.0))

    # Simetrik L (+x) noktaları seç, R (-x) karşılığını ayna eşiyle kilitle
    def _pair(subset: np.ndarray, target_pos_x_mm: Tuple[float, float, float]) -> Tuple[int, int]:
        pos_sub = subset[V[subset, 0] > 0.002]
        v_l = _nearest_in_set(V, pos_sub, target_pos_x_mm)
        v_r = int(mirror_idx[v_l])
        return v_l, v_r

    tip_L, tip_R = _pair(nose, (7.5, -11.5, 72.0))
    dorsum_L, dorsum_R = _pair(nose, (7.0, 5.5, 62.5))
    alare_L, alare_R = _pair(nose, (17.5, -15.5, 57.5))
    alar_base_L, alar_base_R = _pair(nose, (16.5, -20.5, 53.5))
    alar_crease_L, alar_crease_R = _pair(nose, (18.5, -18.0, 51.0))
    nostril_center_L, nostril_center_R = _pair(nose, (8.5, -19.5, 60.5))

    # Göz iç köşeleri, dudak ve çene (F15 ölçüm çizgileri & kanonik referans için)
    endocanthion_L, endocanthion_R = _pair(eyes, (16.5, 21.0, 46.0))
    labrale_superius = _nearest_in_set(V, lips, (0.3, -34.0, 60.0))
    cheilion_L, cheilion_R = _pair(lips, (25.0, -45.0, 43.0))

    # Çene ucu (menton): ön alt orta hat
    chin_cand = all_idx[(np.abs(V[:, 0]) < 0.004) & (V[:, 2] > 0.025) & (V[:, 1] < -0.070)]
    menton = int(chin_cand[int(np.argmin(V[chin_cand, 1]))]) if len(chin_cand) else _nearest_in_set(V, all_idx, (0.0, -90.0, 40.0))

    # Burun deliği iç bölgesi (`nostril` — B-V tamamlamada delik derinliğini korur)
    graph = build_edge_graph(fm.v_template, fm.faces)
    d_nostril = dijkstra_geodesic_distances(graph, [nostril_center_L, nostril_center_R], max_dist=0.008)
    nostril_region = sorted(
        int(i)
        for i in nose
        if d_nostril[i] <= 0.0065 and V[i, 1] < V[pronasale, 1] - 0.004
    )

    points = {
        "nasion": nasion,
        "rhinion": rhinion,
        "supratip": supratip,
        "pronasale": pronasale,
        "tip_L": tip_L,
        "tip_R": tip_R,
        "dorsum_L": dorsum_L,
        "dorsum_R": dorsum_R,
        "columella_mid": columella_mid,
        "subnasale": subnasale,
        "alare_L": alare_L,
        "alare_R": alare_R,
        "alar_base_L": alar_base_L,
        "alar_base_R": alar_base_R,
        "alar_crease_L": alar_crease_L,
        "alar_crease_R": alar_crease_R,
        "nostril_center_L": nostril_center_L,
        "nostril_center_R": nostril_center_R,
        "endocanthion_L": endocanthion_L,
        "endocanthion_R": endocanthion_R,
        "labrale_superius": labrale_superius,
        "cheilion_L": cheilion_L,
        "cheilion_R": cheilion_R,
        "menton": menton,
    }
    return {
        "version": 1,
        "template": "FLAME 2023 Open (5023 verts)",
        "points": points,
        "regions": {"nostril": nostril_region},
    }


def _geodesic_falloff(
    graph: Sequence[Sequence[Tuple[int, float]]],
    core_seeds: Sequence[int],
    r_inner_m: float,
    r_outer_m: float,
    allowed_mask: np.ndarray,
    *,
    boundary_fade: Optional[np.ndarray] = None,
    zero_seeds: Sequence[int] = (),
    zero_radius_m: float = 0.008,
    mirror_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Çekirdek noktada `w = 1`, `[r_inner, r_outer]` arasında smoothstep ile `0`'a inen ağırlık."""
    d = dijkstra_geodesic_distances(graph, core_seeds, max_dist=r_outer_m * 1.25)
    w = 1.0 - smoothstep(r_inner_m, r_outer_m, d)
    w[~allowed_mask] = 0.0
    if boundary_fade is not None:
        w *= boundary_fade

    # Hariç tutulan bölgeleri yumuşakça sıfırla (ör. nose_length için nasion w=0)
    if zero_seeds:
        dz = dijkstra_geodesic_distances(graph, zero_seeds, max_dist=zero_radius_m * 1.5)
        w *= smoothstep(0.0, zero_radius_m, dz)
        for zs in zero_seeds:
            w[int(zs)] = 0.0

    # Çekirdek noktalar kesinlikle w=1 olsun (mm doğruluk garantisi)
    for cs in core_seeds:
        w[int(cs)] = 1.0

    # 4 iterasyonlu yumuşak komşuluk geçişi (basamak oluşmaz; çekirdek ve sıfır noktalar sabit kalır)
    pinned_one = {int(cs) for cs in core_seeds}
    pinned_zero = {int(zs) for zs in zero_seeds}
    for _ in range(4):
        w_next = w.copy()
        for u in range(len(graph)):
            if u in pinned_one or u in pinned_zero or not allowed_mask[u]:
                continue
            nbs = graph[u]
            if not nbs:
                continue
            avg = sum(w[nb] for nb, _ in nbs) / len(nbs)
            w_next[u] = 0.45 * w[u] + 0.55 * avg
        w = w_next

    # Simetrik ağırlık garanti et (sağ/sol eşit etki)
    if mirror_idx is not None:
        w = 0.5 * (w + w[mirror_idx])
        for cs in core_seeds:
            w[int(cs)] = 1.0
            w[int(mirror_idx[int(cs)])] = 1.0
        for zs in zero_seeds:
            w[int(zs)] = 0.0

    return np.clip(w, 0.0, 1.0)


def build_all_tool_regions(
    fm: FlameModel,
    anchors: Dict[str, int],
    mirror_idx: np.ndarray,
) -> Dict[str, Dict[str, List[float]]]:
    """12 burun aracının tamamı için jeodezik + smoothstep bölge ağırlıklarını hesaplar."""
    n = fm.v_template.shape[0]
    graph = build_edge_graph(fm.v_template, fm.faces)

    # Burun maskesi + 16 mm yumuşak dış kenar bandı (basamaksız geçiş için)
    nose_idx = np.sort(np.unique(fm.masks["nose"]))
    d_from_nose = dijkstra_geodesic_distances(graph, nose_idx, max_dist=0.020)
    soft_nose_mask = d_from_nose <= 0.018
    nose_boundary_fade = 1.0 - smoothstep(0.004, 0.018, d_from_nose)

    A = anchors
    weights_map: Dict[str, np.ndarray] = {}

    # 1. dorsum_hump: rinion çevresi, nazion ve supratipte söner
    weights_map["dorsum_hump"] = _geodesic_falloff(
        graph, [A["rhinion"]], 0.005, 0.020, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"], A["pronasale"]], zero_radius_m=0.009, mirror_idx=mirror_idx,
    )

    # 2. tip_projection: uç lobülü (pronasale, tip_L, tip_R)
    weights_map["tip_projection"] = _geodesic_falloff(
        graph, [A["pronasale"], A["tip_L"], A["tip_R"]], 0.006, 0.024, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"]], zero_radius_m=0.010, mirror_idx=mirror_idx,
    )

    # 3. tip_rotation: uç, kolumella, infratip (pronasale + subnasale w=1, supratipten sırta doğru yumuşak söner)
    weights_map["tip_rotation"] = _geodesic_falloff(
        graph, [A["pronasale"], A["columella_mid"], A["subnasale"], A["tip_L"], A["tip_R"]],
        0.006, 0.024, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"]], zero_radius_m=0.012, mirror_idx=mirror_idx,
    )

    # 4. tip_width: uç lobülü (tip_L/R w=1)
    weights_map["tip_width"] = _geodesic_falloff(
        graph, [A["tip_L"], A["tip_R"]], 0.005, 0.018, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"], A["rhinion"], A["alar_base_L"], A["alar_base_R"]],
        zero_radius_m=0.007, mirror_idx=mirror_idx,
    )

    # 5. alar_base_width: kanat tabanı (alar_base_L/R w=1, yumuşak geniş geçişle sıfır katlanma)
    weights_map["alar_base_width"] = _geodesic_falloff(
        graph, [A["alar_base_L"], A["alar_base_R"]], 0.008, 0.026, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"]], zero_radius_m=0.010, mirror_idx=mirror_idx,
    )

    # 6. dorsum_width: sırt şeridi (dorsum_L/R w=1)
    weights_map["dorsum_width"] = _geodesic_falloff(
        graph, [A["dorsum_L"], A["dorsum_R"]], 0.005, 0.018, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["pronasale"], A["alar_base_L"], A["alar_base_R"]], zero_radius_m=0.008, mirror_idx=mirror_idx,
    )

    # 7. radix: nazion çevresi (nasion w=1)
    weights_map["radix"] = _geodesic_falloff(
        graph, [A["nasion"]], 0.005, 0.020, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["pronasale"], A["supratip"]], zero_radius_m=0.010, mirror_idx=mirror_idx,
    )

    # 8. nose_length: alt burun (pronasale, columella, subnasale w=1; nasion KESİNLİKLE w=0)
    weights_map["nose_length"] = _geodesic_falloff(
        graph, [A["pronasale"], A["columella_mid"], A["subnasale"], A["tip_L"], A["tip_R"]],
        0.009, 0.028, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"]], zero_radius_m=0.012, mirror_idx=mirror_idx,
    )
    weights_map["nose_length"][A["nasion"]] = 0.0

    # 9. columella_show: kolumella (columella_mid w=1)
    weights_map["columella_show"] = _geodesic_falloff(
        graph, [A["columella_mid"]], 0.0045, 0.016, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"], A["rhinion"], A["alar_base_L"], A["alar_base_R"]],
        zero_radius_m=0.007, mirror_idx=mirror_idx,
    )

    # 10. alar_flare: kanat lobülü (alare_L/R w=1)
    weights_map["alar_flare"] = _geodesic_falloff(
        graph, [A["alare_L"], A["alare_R"]], 0.005, 0.018, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"], A["rhinion"], A["pronasale"]], zero_radius_m=0.008, mirror_idx=mirror_idx,
    )

    # 11. deviation: tüm burun (nose maskesi w=1, kenarda yumuşak söner)
    w_dev = np.zeros(n, dtype=np.float64)
    w_dev[nose_idx] = 1.0
    w_dev = np.maximum(w_dev, 1.0 - smoothstep(0.0, 0.016, d_from_nose))
    w_dev = 0.5 * (w_dev + w_dev[mirror_idx])
    for k in ("nasion", "rhinion", "supratip", "pronasale", "columella_mid", "subnasale"):
        w_dev[A[k]] = 1.0
    weights_map["deviation"] = w_dev

    # 12. supratip: supratip çukurluğu (supratip w=1)
    weights_map["supratip"] = _geodesic_falloff(
        graph, [A["supratip"]], 0.004, 0.015, soft_nose_mask,
        boundary_fade=nose_boundary_fade,
        zero_seeds=[A["nasion"], A["pronasale"]], zero_radius_m=0.006, mirror_idx=mirror_idx,
    )

    # Seyrek JSON formatına sıkıştır (küçük dosya, anında yükleme)
    sparse: Dict[str, Dict[str, List[float]]] = {}
    for tid, w_arr in weights_map.items():
        nz = np.nonzero(w_arr > 1e-4)[0]
        sparse[tid] = {
            "indices": [int(i) for i in nz],
            "weights": [round(float(w_arr[i]), 5) for i in nz],
        }
    return sparse


def main() -> int:
    flame_dir = REPO_ROOT / "assets" / "flame"
    template_dir = REPO_ROOT / "assets" / "template"
    template_dir.mkdir(parents=True, exist_ok=True)

    fm = FlameModel.from_assets(flame_dir)
    mirror_idx = compute_mirror_indices(fm.v_template)

    anchors_doc = build_anatomical_anchors(fm, mirror_idx)
    regions_doc = build_all_tool_regions(fm, anchors_doc["points"], mirror_idx)

    (template_dir / "anchors.json").write_text(
        json.dumps(anchors_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (template_dir / "mirror.json").write_text(
        json.dumps({"version": 1, "mirror": mirror_idx.tolist()}) + "\n", encoding="utf-8"
    )
    (template_dir / "regions.json").write_text(
        json.dumps({"version": 1, "num_vertices": int(fm.v_template.shape[0]), "regions": regions_doc}) + "\n",
        encoding="utf-8",
    )

    if fm.vt is not None and fm.ft is not None:
        v_map, vt_map, _ = build_uv_seam_split_table(fm.faces, fm.ft)
        (template_dir / "split_map.json").write_text(
            json.dumps({"version": 1, "flameVertexMap": v_map.tolist(), "vtMap": vt_map.tolist()}) + "\n",
            encoding="utf-8",
        )

    # Simetri ve anatomik özet raporu
    pts = anchors_doc["points"]
    V = fm.v_template * 1000.0
    print("Üretildi:", template_dir)
    for pair in ("tip", "dorsum", "alare", "alar_base", "alar_crease", "nostril_center", "endocanthion"):
        vl, vr = V[pts[f"{pair}_L"]], V[pts[f"{pair}_R"]]
        print(
            f"  {pair:14s}: L=({vl[0]:+5.1f},{vl[1]:+5.1f},{vl[2]:+5.1f}) "
            f"R=({vr[0]:+5.1f},{vr[1]:+5.1f},{vr[2]:+5.1f}) mm  width={abs(vl[0]-vr[0]):.1f} mm"
        )
    print(f"  nostril region: {len(anchors_doc['regions']['nostril'])} verts")
    print(f"  regions.json  : {len(regions_doc)} araç")
    return 0


if __name__ == "__main__":
    sys.exit(main())
