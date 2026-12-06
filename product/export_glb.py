"""Standart Binary glTF 2.0 (`.glb`) dokulu kafa dışa aktarıcısı (`product/export_glb.py`).

Özellikler:
- Saf Python (`struct` + `json` + `PIL`), sıfır harici binary bağımlılık.
- FLAME kanonik eksenleri (x sağ, y yukarı, z öne, METRE) glTF eksenleriyle birebir aynıdır.
- `build_uv_seam_split_table` ile 5118 UV-dikişsiz vertex üretir ve `mesh.extras.flameVertexMap`
  alanına 5118 → 5023 FLAME eşleme dizisini yazar; böylece tarayıcıdaki 12 burun aracı
  doku yırtılması olmadan anında uygulanır.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from product.flame_io import build_uv_seam_split_table
from product.texture_bake import compute_vertex_normals


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def export_textured_glb(
    out_glb_path: Path | str,
    verts: np.ndarray,
    faces: np.ndarray,
    vt: np.ndarray,
    ft: np.ndarray,
    texture_rgb: np.ndarray,
    *,
    mesh_name: str = "FlameHead",
) -> Path:
    """Dokulu FLAME kafasını gömülü PNG dokulu geçerli Binary glTF 2.0 (`.glb`) olarak yazar."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    uv_raw = np.asarray(vt, dtype=np.float32)
    ft_arr = np.asarray(ft, dtype=np.int32)

    # Smooth vertex normals (5023 FLAME vertex üzerinde)
    normals_5023 = compute_vertex_normals(v, f).astype(np.float32)

    # UV dikişi ayır (5118 vertex, sıfır doku yırtılması)
    v_map, vt_map, split_faces = build_uv_seam_split_table(f, ft_arr)
    positions = np.ascontiguousarray(v[v_map], dtype=np.float32)
    normals = np.ascontiguousarray(normals_5023[v_map], dtype=np.float32)

    # glTF UV V ekseni üstten aşağı (1 - v_flame)
    texcoords = np.empty((len(vt_map), 2), dtype=np.float32)
    texcoords[:, 0] = uv_raw[vt_map, 0]
    texcoords[:, 1] = 1.0 - uv_raw[vt_map, 1]
    texcoords = np.ascontiguousarray(texcoords, dtype=np.float32)

    indices = np.ascontiguousarray(split_faces.reshape(-1), dtype=np.uint32)

    # PNG dokuyu belleğe kodla (compress_level=3: kayıpsız + optimize=True'ya göre ~10× hızlı!)
    png_buf = io.BytesIO()
    Image.fromarray(np.asarray(texture_rgb, dtype=np.uint8)).save(
        png_buf, format="PNG", compress_level=3
    )
    png_bytes = png_buf.getvalue()

    # Tek binary buffer içinde 4-byte hizalı dilimler
    pos_bytes = _pad4(positions.tobytes())
    nrm_bytes = _pad4(normals.tobytes())
    uv_bytes = _pad4(texcoords.tobytes())
    idx_bytes = _pad4(indices.tobytes())
    img_bytes = _pad4(png_bytes)

    off_pos = 0
    off_nrm = off_pos + len(pos_bytes)
    off_uv = off_nrm + len(nrm_bytes)
    off_idx = off_uv + len(uv_bytes)
    off_img = off_idx + len(idx_bytes)
    bin_blob = pos_bytes + nrm_bytes + uv_bytes + idx_bytes + img_bytes

    pos_min = positions.min(axis=0).astype(float).tolist()
    pos_max = positions.max(axis=0).astype(float).tolist()
    n_verts = int(positions.shape[0])
    n_idx = int(indices.shape[0])

    gltf = {
        "asset": {"version": "2.0", "generator": "PlanB-ProSicht-3DNose"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": mesh_name}],
        "meshes": [
            {
                "name": mesh_name,
                "extras": {"flameVertexMap": v_map.tolist()},
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                        },
                        "indices": 3,
                        "material": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "SkinMaterial",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                },
                "doubleSided": False,
            }
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [
            {
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 33071,     # CLAMP_TO_EDGE
                "wrapT": 33071,
            }
        ],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": off_pos, "byteLength": len(positions.tobytes()), "target": 34962},
            {"buffer": 0, "byteOffset": off_nrm, "byteLength": len(normals.tobytes()), "target": 34962},
            {"buffer": 0, "byteOffset": off_uv, "byteLength": len(texcoords.tobytes()), "target": 34962},
            {"buffer": 0, "byteOffset": off_idx, "byteLength": len(indices.tobytes()), "target": 34963},
            {"buffer": 0, "byteOffset": off_img, "byteLength": len(png_bytes)},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,  # FLOAT
                "count": n_verts,
                "type": "VEC3",
                "min": pos_min,
                "max": pos_max,
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC2",
            },
            {
                "bufferView": 3,
                "componentType": 5125,  # UNSIGNED_INT
                "count": n_idx,
                "type": "SCALAR",
            },
        ],
    }

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)

    glb = bytearray()
    glb.extend(struct.pack("<III", 0x46546C67, 2, total_len))  # magic "glTF", version 2
    glb.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))  # JSON chunk
    glb.extend(json_bytes)
    glb.extend(struct.pack("<II", len(bin_blob), 0x004E4942))  # BIN chunk
    glb.extend(bin_blob)

    out_path = Path(out_glb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(glb))
    return out_path
