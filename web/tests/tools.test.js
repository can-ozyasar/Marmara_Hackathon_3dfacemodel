import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import {
  applyTools,
  buildChangesJson,
  computeClinicalMetrics,
  computeDiffHeatmapColors,
  measureTool,
} from '../src/tools.js';

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const toolsDoc = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'assets', 'tools.json'), 'utf8'));
const anchorsDoc = JSON.parse(
  fs.readFileSync(path.join(REPO_ROOT, 'assets', 'template', 'anchors.json'), 'utf8'),
);
const regionsDoc = JSON.parse(
  fs.readFileSync(path.join(REPO_ROOT, 'assets', 'template', 'regions.json'), 'utf8'),
);
const mirrorDoc = JSON.parse(
  fs.readFileSync(path.join(REPO_ROOT, 'assets', 'template', 'mirror.json'), 'utf8'),
);

// Gerçek FLAME 2023 Open şablonunu (5023 vertex + 9976 üçgen) oku
const flameRaw = JSON.parse(
  execFileSync(
    'python3',
    [
      '-c',
      `import json, numpy as np
d = np.load("${path.join(REPO_ROOT, 'assets', 'flame', 'flame2023_open.npz')}")
print(json.dumps({"v": d["v_template"].reshape(-1).tolist(), "f": d["faces"].reshape(-1).tolist()}))`,
    ],
    { maxBuffer: 64 * 1024 * 1024 },
  ).toString('utf8'),
);

const BASE_POS = new Float32Array(flameRaw.v);
const FACES = new Int32Array(flameRaw.f);
const CTX = {
  tools: toolsDoc.tools,
  regions: regionsDoc.regions,
  anchors: anchorsDoc.points,
  mirror: mirrorDoc.mirror,
};

function minTriangleAreaAndFlipped(basePos, curPos, faces) {
  let minArea = Infinity;
  let flipped = 0;
  for (let i = 0; i < faces.length; i += 3) {
    const a = faces[i] * 3;
    const b = faces[i + 1] * 3;
    const c = faces[i + 2] * 3;
    // Orijinal normal
    const bu1 = basePos[b] - basePos[a], bu2 = basePos[b + 1] - basePos[a + 1], bu3 = basePos[b + 2] - basePos[a + 2];
    const bv1 = basePos[c] - basePos[a], bv2 = basePos[c + 1] - basePos[a + 1], bv3 = basePos[c + 2] - basePos[a + 2];
    const bnx = bu2 * bv3 - bu3 * bv2;
    const bny = bu3 * bv1 - bu1 * bv3;
    const bnz = bu1 * bv2 - bu2 * bv1;

    // Yeni normal
    const u1 = curPos[b] - curPos[a], u2 = curPos[b + 1] - curPos[a + 1], u3 = curPos[b + 2] - curPos[a + 2];
    const v1 = curPos[c] - curPos[a], v2 = curPos[c + 1] - curPos[a + 1], v3 = curPos[c + 2] - curPos[a + 2];
    const nx = u2 * v3 - u3 * v2;
    const ny = u3 * v1 - u1 * v3;
    const nz = u1 * v2 - u2 * v1;

    const area = 0.5 * Math.hypot(nx, ny, nz);
    if (area < minArea) minArea = area;
    if (bnx * nx + bny * ny + bnz * nz <= 0) flipped += 1;
  }
  return { minArea, flipped };
}

describe('12 Burun Aracı — Gerçek FLAME 2023 Open mm/derece ve Bütünlük Testleri', () => {
  it('tüm 12 araç (6 temel + 6 ek) tanımlı ve bölge ağırlıkları mevcut', () => {
    expect(toolsDoc.tools).toHaveLength(12);
    expect(toolsDoc.tools.filter((t) => t.level === 'temel')).toHaveLength(6);
    expect(toolsDoc.tools.filter((t) => t.level === 'ek')).toHaveLength(6);
    for (const t of toolsDoc.tools) {
      expect(regionsDoc.regions[t.id].indices.length).toBeGreaterThan(10);
    }
  });

  for (const tool of toolsDoc.tools) {
    it(`araç [${tool.id}] (${tool.unit}) kaydırıcı değerini %1 toleransla uygular`, () => {
      if (tool.type === 'percent_mirror') {
        // Bilerek 3 mm eğri bir burun oluştur, %50 ve %100 düzeltmeyi test et
        const crooked = new Float32Array(BASE_POS);
        for (const vi of regionsDoc.regions.deviation.indices) {
          crooked[vi * 3] += 0.003;
        }
        const before = measureTool(tool, crooked, anchorsDoc.points);
        const half = applyTools(crooked, { deviation: 50 }, CTX);
        const full = applyTools(crooked, { deviation: 100 }, CTX);
        const mHalf = measureTool(tool, half, anchorsDoc.points);
        const mFull = measureTool(tool, full, anchorsDoc.points);
        expect(mHalf).toBeCloseTo(before * 0.5, 1);
        expect(mFull).toBeLessThan(0.15);
        return;
      }

      const baseVal = measureTool(tool, BASE_POS, anchorsDoc.points);
      for (const targetDelta of [tool.min, tool.max]) {
        const deformed = applyTools(BASE_POS, { [tool.id]: targetDelta }, CTX);
        const afterVal = measureTool(tool, deformed, anchorsDoc.points);
        const actualDelta = afterVal - baseVal;
        const tol = Math.max(Math.abs(targetDelta) * 0.01, 0.02);
        expect(Math.abs(actualDelta - targetDelta)).toBeLessThanOrEqual(tol);
      }
    });
  }

  it('simetrik genişlik araçlarında sağ ve sol yer değiştirme eşit', () => {
    const symTools = toolsDoc.tools.filter((t) => t.symmetric);
    expect(symTools.length).toBe(4);
    for (const tool of symTools) {
      const def = applyTools(BASE_POS, { [tool.id]: tool.min }, CTX);
      const aL = anchorsDoc.points[tool.measure.a] * 3;
      const aR = anchorsDoc.points[tool.measure.b] * 3;
      const dL = Math.abs(def[aL] - BASE_POS[aL]);
      const dR = Math.abs(def[aR] - BASE_POS[aR]);
      expect(Math.abs(dL - dR)).toBeLessThan(1e-6);
    }
  });

  it('aralık uçlarında NaN yok, ters dönmüş üçgen yok ve minimum alan > 0', () => {
    for (const tool of toolsDoc.tools) {
      for (const extreme of [tool.min, tool.max]) {
        const def = applyTools(BASE_POS, { [tool.id]: extreme }, CTX);
        for (let i = 0; i < def.length; i++) {
          expect(Number.isFinite(def[i])).toBe(true);
        }
        const { minArea, flipped } = minTriangleAreaAndFlipped(BASE_POS, def, FACES);
        expect(minArea).toBeGreaterThan(0);
        expect(flipped).toBe(0);
      }
    }
  });

  it('komşu vertexler arası geçiş yumuşak (basamak yok)', () => {
    for (const tool of toolsDoc.tools) {
      const def = applyTools(BASE_POS, { [tool.id]: tool.max || tool.min }, CTX);
      let maxEdgeJumpMm = 0;
      for (let i = 0; i < FACES.length; i += 3) {
        const idx = [FACES[i], FACES[i + 1], FACES[i + 2]];
        for (let e = 0; e < 3; e++) {
          const a = idx[e] * 3;
          const b = idx[(e + 1) % 3] * 3;
          const dax = def[a] - BASE_POS[a], day = def[a + 1] - BASE_POS[a + 1], daz = def[a + 2] - BASE_POS[a + 2];
          const dbx = def[b] - BASE_POS[b], dby = def[b + 1] - BASE_POS[b + 1], dbz = def[b + 2] - BASE_POS[b + 2];
          const jump = Math.hypot(dax - dbx, day - dby, daz - dbz) * 1000.0;
          if (jump > maxEdgeJumpMm) maxEdgeJumpMm = jump;
        }
      }
      expect(maxEdgeJumpMm).toBeLessThan(2.5);
    }
  });

  it('5023 vertex güncelleme hızı < 5 ms (gerçek zamanlı tarayıcı hedefi)', () => {
    const allActive = {
      dorsum_hump: -2.0,
      tip_projection: 2.0,
      tip_rotation: 8.0,
      tip_width: -1.5,
      alar_base_width: -2.0,
      dorsum_width: -1.0,
    };
    // Isınma
    applyTools(BASE_POS, allActive, CTX);
    const iters = 30;
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) {
      applyTools(BASE_POS, allActive, CTX);
    }
    const avgMs = (performance.now() - t0) / iters;
    expect(avgMs).toBeLessThan(5.0);
  });

  it('F12 changes.json, F15 klinik ölçümler ve F16 mm ısı haritası tutarlı', () => {
    const vals = { dorsum_hump: -2.0, tip_rotation: 6.0 };
    const def = applyTools(BASE_POS, vals, CTX);
    const changes = buildChangesJson(vals, toolsDoc.tools, 'kisi1_before.glb');
    expect(changes.version).toBe(1);
    expect(changes.changes).toHaveLength(2);

    const metrics = computeClinicalMetrics(def, anchorsDoc.points);
    expect(metrics.nose_length_mm).toBeGreaterThan(30);
    expect(metrics.alar_base_width_mm).toBeGreaterThan(20);

    const heat = computeDiffHeatmapColors(BASE_POS, def, 5.0);
    expect(heat.length).toBe(BASE_POS.length);
  });
});
