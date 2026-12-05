/**
 * 12 Burun Düzenleme Aracı — Tarayıcı İçi Deformasyon ve Klinik Ölçüm Motoru (`web/src/tools.js`).
 *
 * Sözleşme (ortak_sozlesme.md §5.1):
 * - Topoloji: FLAME 2023 Open (5023 vertex), birim: METRE.
 * - Eksenler: x sağ (ekranda sağ / kişinin solu), y yukarı, z öne.
 * - Araçlar toplamsal ve bağımsız: p' = p + Σ d_t(p).
 * - Güncelleme hızı: 5k vertex için < 5 ms.
 */

export function getAnchorPos(positions, anchors, name) {
  const idx = anchors[name];
  if (idx === undefined) {
    throw new Error(`Bilinmeyen anatomik nokta: ${name}`);
  }
  const o = idx * 3;
  return [positions[o], positions[o + 1], positions[o + 2]];
}

function getMidlineX(basePositions, anchors) {
  const keys = ['nasion', 'rhinion', 'pronasale', 'subnasale'];
  let sum = 0;
  let cnt = 0;
  for (const k of keys) {
    if (anchors[k] !== undefined) {
      sum += basePositions[anchors[k] * 3];
      cnt += 1;
    }
  }
  return cnt > 0 ? sum / cnt : 0;
}

/**
 * 12 aracın kaydırıcı değerlerini 5023-vertex temel konumlara toplamsal olarak uygular.
 *
 * @param {Float32Array} basePositions - (5023 * 3) metre cinsinden düzenlenmemiş konumlar
 * @param {Record<string, number>} values - { tool_id: value }
 * @param {{ tools: Array, regions: Record<string, {indices: number[], weights: number[]}>, anchors: Record<string, number>, mirror: number[] }} ctx
 * @returns {Float32Array} yeni 5023*3 konum dizisi
 */
export function applyTools(basePositions, values, ctx) {
  const out = new Float32Array(basePositions);
  const { tools, regions, anchors, mirror } = ctx;
  const xMid = getMidlineX(basePositions, anchors);

  for (const tool of tools) {
    const val = Number(values[tool.id] ?? tool.default ?? 0);
    if (!Number.isFinite(val) || Math.abs(val) < 1e-9) continue;

    const reg = regions[tool.id];
    if (!reg || !reg.indices || reg.indices.length === 0) continue;
    const { indices, weights } = reg;

    if (tool.type === 'translate') {
      const [dx, dy, dz] = tool.direction;
      const scaleM = val / 1000.0;
      for (let k = 0; k < indices.length; k++) {
        const o = indices[k] * 3;
        const m = scaleM * weights[k];
        out[o] += m * dx;
        out[o + 1] += m * dy;
        out[o + 2] += m * dz;
      }
    } else if (tool.type === 'translate_axis') {
      // Kişide hesaplanan birim vektör (ör. nasion -> pronasale)
      const pFrom = getAnchorPos(basePositions, anchors, tool.direction.from);
      const pTo = getAnchorPos(basePositions, anchors, tool.direction.to);
      const vx = pTo[0] - pFrom[0];
      const vy = pTo[1] - pFrom[1];
      const vz = pTo[2] - pFrom[2];
      const len = Math.hypot(vx, vy, vz) || 1.0;
      const ux = vx / len;
      const uy = vy / len;
      const uz = vz / len;
      const scaleM = val / 1000.0;
      for (let k = 0; k < indices.length; k++) {
        const o = indices[k] * 3;
        const m = scaleM * weights[k];
        out[o] += m * ux;
        out[o + 1] += m * uy;
        out[o + 2] += m * uz;
      }
    } else if (tool.type === 'scale_x_total') {
      // Her yarı toplam genişlik değişiminin yarısı kadar kayar; orta düzlem (|dx| < 4 mm) yumuşak rampa
      // Tüm ölçüm noktaları (tip_L/R ±7mm, dorsum ±7mm, alar_base ±15mm, alare ±16mm) > 4mm olduğundan ±1.000 tam ölçek alır
      const halfM = (val / 1000.0) * 0.5;
      const rampM = 0.004;
      for (let k = 0; k < indices.length; k++) {
        const o = indices[k] * 3;
        const dxCenter = basePositions[o] - xMid;
        const sgn = Math.max(-1.0, Math.min(1.0, dxCenter / rampM));
        out[o] += sgn * halfM * weights[k];
      }
    } else if (tool.type === 'rotate_x') {
      // Pivot: alar_crease_L/R orta noktasının orta düzleme (x = xMid) izdüşümü
      const pA = getAnchorPos(basePositions, anchors, tool.pivot.a);
      const pB = getAnchorPos(basePositions, anchors, tool.pivot.b);
      const py = 0.5 * (pA[1] + pB[1]);
      const pz = 0.5 * (pA[2] + pB[2]);
      // +değer = burun ucu YUKARI kalkar (+z -> +y yönüne dönüş: y' = y cos + z sin, z' = -y sin + z cos)
      const radPerUnit = (val * Math.PI) / 180.0;
      for (let k = 0; k < indices.length; k++) {
        const o = indices[k] * 3;
        const theta = radPerUnit * weights[k];
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        const ry = basePositions[o + 1] - py;
        const rz = basePositions[o + 2] - pz;
        const ny = ry * c + rz * s + py;
        const nz = -ry * s + rz * c + pz;
        out[o + 1] += ny - basePositions[o + 1];
        out[o + 2] += nz - basePositions[o + 2];
      }
    } else if (tool.type === 'percent_mirror') {
      // Eğrilik düzeltme: s(p_i) = 0.5 * (p_i + reflect_x(p_{mirror[i]}))
      const frac = Math.max(0, Math.min(1, val / 100.0));
      for (let k = 0; k < indices.length; k++) {
        const vi = indices[k];
        const mi = mirror[vi];
        const o = vi * 3;
        const mo = mi * 3;
        const px = basePositions[o];
        const py = basePositions[o + 1];
        const pz = basePositions[o + 2];
        // x=0 orta düzlemine göre yansıtılmış ayna eşi
        const sx = 0.5 * (px - basePositions[mo]);
        const sy = 0.5 * (py + basePositions[mo + 1]);
        const sz = 0.5 * (pz + basePositions[mo + 2]);
        const f = frac * weights[k];
        out[o] += f * (sx - px);
        out[o + 1] += f * (sy - py);
        out[o + 2] += f * (sz - pz);
      }
    }
  }

  return out;
}

/**
 * Bir aracın doğrulama ölçüsünü mm veya derece cinsinden hesaplar (ortak_sozlesme.md §5.1).
 */
export function measureTool(tool, positions, anchors) {
  const m = tool.measure;
  if (!m) return 0;

  if (m.kind === 'point_z') {
    return getAnchorPos(positions, anchors, m.anchor)[2] * 1000.0;
  }
  if (m.kind === 'point_neg_z') {
    return -getAnchorPos(positions, anchors, m.anchor)[2] * 1000.0;
  }
  if (m.kind === 'point_neg_y') {
    return -getAnchorPos(positions, anchors, m.anchor)[1] * 1000.0;
  }
  if (m.kind === 'distance_x') {
    const a = getAnchorPos(positions, anchors, m.a);
    const b = getAnchorPos(positions, anchors, m.b);
    return Math.abs(a[0] - b[0]) * 1000.0;
  }
  if (m.kind === 'distance_3d') {
    const a = getAnchorPos(positions, anchors, m.a);
    const b = getAnchorPos(positions, anchors, m.b);
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 1000.0;
  }
  if (m.kind === 'angle_yz') {
    const a = getAnchorPos(positions, anchors, m.from);
    const b = getAnchorPos(positions, anchors, m.to);
    return (Math.atan2(b[1] - a[1], b[2] - a[2]) * 180.0) / Math.PI;
  }
  if (m.kind === 'midline_abs_x') {
    let sum = 0;
    for (const name of m.anchors) {
      sum += Math.abs(getAnchorPos(positions, anchors, name)[0]) * 1000.0;
    }
    return sum / m.anchors.length;
  }
  return 0;
}

/**
 * F15 Klinik Ölçümler: alın–burun açısı, burun–dudak (nazolabial) açısı,
 * burun ucu çıkıklığı, burun uzunluğu, kanat tabanı ve sırt genişliği.
 */
export function computeClinicalMetrics(positions, anchors) {
  const nasion = getAnchorPos(positions, anchors, 'nasion');
  const rhinion = getAnchorPos(positions, anchors, 'rhinion');
  const pronasale = getAnchorPos(positions, anchors, 'pronasale');
  const subnasale = getAnchorPos(positions, anchors, 'subnasale');
  const columella = getAnchorPos(positions, anchors, 'columella_mid');
  const upperLip = getAnchorPos(positions, anchors, 'labrale_superius');
  const alarL = getAnchorPos(positions, anchors, 'alar_base_L');
  const alarR = getAnchorPos(positions, anchors, 'alar_base_R');
  const creaseL = getAnchorPos(positions, anchors, 'alar_crease_L');
  const creaseR = getAnchorPos(positions, anchors, 'alar_crease_R');
  const tipL = getAnchorPos(positions, anchors, 'tip_L');
  const tipR = getAnchorPos(positions, anchors, 'tip_R');
  const dorsumL = getAnchorPos(positions, anchors, 'dorsum_L');
  const dorsumR = getAnchorPos(positions, anchors, 'dorsum_R');

  const dist3 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * 1000.0;
  const angleBetween2D = (u, v) => {
    const dot = u[0] * v[0] + u[1] * v[1];
    const nu = Math.hypot(u[0], u[1]) || 1;
    const nv = Math.hypot(v[0], v[1]) || 1;
    return (Math.acos(Math.max(-1, Math.min(1, dot / (nu * nv)))) * 180.0) / Math.PI;
  };

  // Alın-burun (nazofrontal) açısı: dikey alın (+y) ile nasion->rhinion (YZ düzlemi)
  const nasofrontalDeg = angleBetween2D([0, 1], [rhinion[2] - nasion[2], rhinion[1] - nasion[1]]);

  // Nazolabial (burun-dudak) açısı: subnasale->columella ile subnasale->upperLip (YZ düzlemi)
  const nasolabialDeg = angleBetween2D(
    [columella[2] - subnasale[2], columella[1] - subnasale[1]],
    [upperLip[2] - subnasale[2], upperLip[1] - subnasale[1]],
  );

  // Burun ucu çıkıklığı: alar_crease orta noktasından pronasale'ye z mesafesi (Goode benzeri)
  const creaseMidZ = 0.5 * (creaseL[2] + creaseR[2]);
  const tipProjectionMm = (pronasale[2] - creaseMidZ) * 1000.0;
  const noseLengthMm = dist3(nasion, pronasale);
  const alarBaseWidthMm = Math.abs(alarL[0] - alarR[0]) * 1000.0;
  const tipWidthMm = Math.abs(tipL[0] - tipR[0]) * 1000.0;
  const dorsumWidthMm = Math.abs(dorsumL[0] - dorsumR[0]) * 1000.0;
  const columellaShowMm = (subnasale[1] - columella[1] + 0.005) * 1000.0;

  return {
    nasofrontal_deg: Number(nasofrontalDeg.toFixed(1)),
    nasolabial_deg: Number(nasolabialDeg.toFixed(1)),
    tip_projection_mm: Number(tipProjectionMm.toFixed(1)),
    nose_length_mm: Number(noseLengthMm.toFixed(1)),
    alar_base_width_mm: Number(alarBaseWidthMm.toFixed(1)),
    tip_width_mm: Number(tipWidthMm.toFixed(1)),
    dorsum_width_mm: Number(dorsumWidthMm.toFixed(1)),
    columella_show_mm: Number(columellaShowMm.toFixed(1)),
  };
}

/**
 * 5023-vertex FLAME konumlarını UV-dikişli 5118-vertex GLB konum dizisine aktarır (< 0.5 ms).
 */
export function mapFlame5023ToSplit(positions5023, flameVertexMap, outBuffer = null) {
  const n = flameVertexMap.length;
  const out = outBuffer && outBuffer.length === n * 3 ? outBuffer : new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const src = flameVertexMap[i] * 3;
    const dst = i * 3;
    out[dst] = positions5023[src];
    out[dst + 1] = positions5023[src + 1];
    out[dst + 2] = positions5023[src + 2];
  }
  return out;
}

/**
 * F16 mm Fark Isı Haritası: vertex başına ||p' - p|| (mm) -> RGB [0, 1].
 * 0 mm: soğuk gri-mavi, 1.5 mm: turkuaz, 3 mm: sarı, ≥ 5 mm: kırmızı.
 */
export function computeDiffHeatmapColors(basePositions, currentPositions, maxMm = 5.0) {
  const n = basePositions.length / 3;
  const colors = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const o = i * 3;
    const dMm =
      Math.hypot(
        currentPositions[o] - basePositions[o],
        currentPositions[o + 1] - basePositions[o + 1],
        currentPositions[o + 2] - basePositions[o + 2],
      ) * 1000.0;
    const t = Math.max(0, Math.min(1, dMm / maxMm));
    let r, g, b;
    if (t < 0.05) {
      r = 0.78;
      g = 0.82;
      b = 0.87;
    } else if (t < 0.35) {
      const u = (t - 0.05) / 0.3;
      r = 0.1 + 0.0 * u;
      g = 0.45 + 0.45 * u;
      b = 0.92 - 0.12 * u;
    } else if (t < 0.7) {
      const u = (t - 0.35) / 0.35;
      r = 0.1 + 0.88 * u;
      g = 0.9 - 0.05 * u;
      b = 0.8 - 0.72 * u;
    } else {
      const u = (t - 0.7) / 0.3;
      r = 0.98;
      g = 0.85 - 0.68 * u;
      b = 0.08;
    }
    colors[o] = r;
    colors[o + 1] = g;
    colors[o + 2] = b;
  }
  return colors;
}

/**
 * F12 Değişiklik JSON'unu kesin şemaya uygun olarak oluşturur.
 */
export function buildChangesJson(values, tools, modelFilename = 'kisi1_before.glb') {
  const changes = [];
  for (const tool of tools) {
    const val = Number(values[tool.id] ?? 0);
    if (Math.abs(val) > 1e-6) {
      changes.push({
        tool: tool.id,
        value: Number(val.toFixed(2)),
        unit: tool.unit,
      });
    }
  }
  return {
    version: 1,
    model: modelFilename,
    units: { length: 'mm', angle: 'deg' },
    changes,
    created_at: new Date().toISOString(),
  };
}
