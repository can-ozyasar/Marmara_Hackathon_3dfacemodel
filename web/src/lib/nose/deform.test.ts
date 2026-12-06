import { describe, expect, it } from 'vitest'
import meshJson from './__fixtures__/template_mesh.json'
import templateJson from './__fixtures__/template.json'
import { buildRig, deform, displacementMm, measurements, pointMm, toolMeasure, type MeshData, type TemplateData } from './deform'
import { TOOLS, zeroValues, type ToolId } from './tools'

const mesh: MeshData = {
  verts: Float32Array.from(meshJson.verts),
  vmapping: Uint32Array.from(meshJson.vmapping),
  uv: Float32Array.from(meshJson.uv),
  faces: Uint32Array.from(meshJson.faces),
}
const template = templateJson as TemplateData
const rig = buildRig(mesh, template)

function withValue(id: ToolId, v: number) {
  const values = zeroValues()
  values[id] = v
  return deform(rig, values)
}

const TOL = { mm: 0.05, '°': 0.1 } as const

describe('nose tools hit the requested change', () => {
  for (const tool of TOOLS.filter((t) => t.id !== 'deviation')) {
    for (const v of [tool.min, tool.max]) {
      it(`${tool.id} ${v} ${tool.unit}`, () => {
        const before = toolMeasure(rig, rig.base, tool.id)
        const after = toolMeasure(rig, withValue(tool.id, v), tool.id)
        expect(Math.abs(after - before - v)).toBeLessThan(TOL[tool.unit as 'mm' | '°'])
      })
    }
  }

  it('deviation straightens a crooked nose by the requested percentage', () => {
    const crooked = mesh.verts.slice()
    const tip = rig.anchors.pronasale
    const tipY = crooked[3 * tip + 1]
    rig.affected.forEach((vi, k) => {
      const w = rig.tools.deviation.w[k]
      const t = (crooked[3 * vi + 1] - tipY) * 1000
      crooked[3 * vi] += (w * 0.0025 * t * t) / 1000
    })
    const crookedRig = buildRig({ ...mesh, verts: crooked }, template)
    const before = toolMeasure(crookedRig, crooked, 'deviation')
    expect(before).toBeGreaterThan(1)
    for (const pct of [50, 100]) {
      const values = zeroValues()
      values.deviation = pct
      const after = toolMeasure(crookedRig, deform(crookedRig, values), 'deviation')
      const expected = before * (1 - pct / 100)
      expect(Math.abs(after - expected)).toBeLessThan(0.1 * before + 0.05)
    }
  })
})

describe('every tool moves the nose the way its label says', () => {
  const P = (pos: Float32Array, name: string) => pointMm(pos, rig.anchors[name])
  const hump = (pos: Float32Array) => pointMm(pos, rig.humpVertex)

  it('dorsal normal points forward and up, away from the face', () => {
    expect(rig.dorsalNormal[2]).toBeGreaterThan(0.3)
    expect(rig.dorsalNormal[1]).toBeGreaterThan(0)
  })
  it('flattening the hump pushes the dorsum back into the face', () => {
    expect(hump(withValue('dorsum_hump', -4))[2]).toBeLessThan(hump(rig.base)[2] - 2.5)
  })
  it('more supratip fullness brings the supratip forward', () => {
    expect(P(withValue('supratip', 2), 'supratip')[2]).toBeGreaterThan(P(rig.base, 'supratip')[2] + 1)
  })
  it('raising the radix brings the nasion forward', () => {
    expect(P(withValue('radix', 3), 'nasion')[2]).toBeGreaterThan(P(rig.base, 'nasion')[2] + 2.5)
  })
  it('projecting the tip brings it forward', () => {
    expect(P(withValue('tip_projection', 4), 'pronasale')[2]).toBeGreaterThan(P(rig.base, 'pronasale')[2] + 3.5)
  })
  it('positive rotation lifts the tip', () => {
    expect(P(withValue('tip_rotation', 15), 'pronasale')[1]).toBeGreaterThan(P(rig.base, 'pronasale')[1] + 2)
  })
  it('showing more columella lowers it', () => {
    expect(P(withValue('columella_show', 3), 'columella_mid')[1]).toBeLessThan(P(rig.base, 'columella_mid')[1] - 2.5)
  })
  it('narrowing the tip pulls both domes towards the midline', () => {
    const out = withValue('tip_width', -3)
    expect(Math.abs(P(out, 'tip_L')[0])).toBeLessThan(Math.abs(P(rig.base, 'tip_L')[0]))
    expect(Math.abs(P(out, 'tip_R')[0])).toBeLessThan(Math.abs(P(rig.base, 'tip_R')[0]))
  })
})

describe('deformation stays local and smooth', () => {
  const affected = new Set(rig.affected)

  for (const tool of TOOLS) {
    it(`${tool.id} only moves the nose and never tears`, () => {
      const v = tool.id === 'deviation' ? 100 : Math.abs(tool.min) > tool.max ? tool.min : tool.max
      const out = withValue(tool.id, v)
      const d = displacementMm(rig.base, out)
      d.forEach((mm, i) => {
        if (!affected.has(i)) expect(mm).toBe(0)
      })
      // Edge strain (relative displacement / edge length) stays moderate, so the surface never folds.
      const f = rig.flameFaces
      let worst = 0
      for (let k = 0; k < f.length; k += 3)
        for (const [a, b] of [
          [f[k], f[k + 1]],
          [f[k + 1], f[k + 2]],
          [f[k + 2], f[k]],
        ]) {
          const da = [0, 1, 2].map((c) => (out[3 * a + c] - rig.base[3 * a + c]) * 1000)
          const db = [0, 1, 2].map((c) => (out[3 * b + c] - rig.base[3 * b + c]) * 1000)
          const len = Math.hypot(...([0, 1, 2].map((c) => (rig.base[3 * a + c] - rig.base[3 * b + c]) * 1000) as [number, number, number]))
          if (len < 1.5) continue
          worst = Math.max(worst, Math.hypot(da[0] - db[0], da[1] - db[1], da[2] - db[2]) / len)
        }
      expect(worst).toBeLessThan(0.6)
    })
  }

  it('hump reduction keeps the radix in place and fades out before the tip', () => {
    const out = withValue('dorsum_hump', -4)
    const d = displacementMm(rig.base, out)
    expect(d[rig.anchors.nasion]).toBeLessThan(0.4)
    expect(d[rig.anchors.pronasale]).toBeLessThan(0.4)
    expect(d[rig.humpVertex]).toBeGreaterThan(3.9)
  })

  it('zero values return the original mesh', () => {
    expect(displacementMm(rig.base, deform(rig, zeroValues())).every((x) => x === 0)).toBe(true)
  })

  it('measurements are anatomically plausible on the template', () => {
    const m = Object.fromEntries(measurements(rig, rig.base).map((x) => [x.id, x.value]))
    expect(m.length).toBeGreaterThan(35)
    expect(m.length).toBeLessThan(65)
    expect(m.nasolabial).toBeGreaterThan(70)
    expect(m.nasolabial).toBeLessThan(140)
    expect(m.nasofrontal).toBeGreaterThan(100)
    expect(m.nasofrontal).toBeLessThan(175)
    expect(m.alar_base).toBeGreaterThan(20)
    expect(m.alar_base).toBeLessThan(45)
  })
})
