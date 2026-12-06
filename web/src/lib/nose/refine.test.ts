import { describe, expect, it } from 'vitest'
import meshJson from './__fixtures__/template_mesh.json'
import { flameFaces } from './deform'
import { buildRefiner, refine } from './refine'

const verts = Float32Array.from(meshJson.verts)
const vmapping = Uint32Array.from(meshJson.vmapping)
const uv = Float32Array.from(meshJson.uv)
const faces = Uint32Array.from(meshJson.faces)
const ff = flameFaces({ verts, vmapping, uv, faces })

describe('display refinement', () => {
  const r = buildRefiner(ff, verts.length / 3, vmapping, uv, faces)

  it('keeps every fitted vertex and puts new points on the original edges', () => {
    const out = refine(r, verts)
    expect(Array.from(out.subarray(0, verts.length))).toEqual(Array.from(verts))
    expect(out.every(Number.isFinite)).toBe(true)
    const lv = r.levels[0]
    const a = lv.edges[0]
    const b = lv.edges[1]
    const o = lv.nIn
    for (let k = 0; k < 3; k++) {
      expect(out[3 * o + k]).toBeCloseTo((verts[3 * a + k] + verts[3 * b + k]) / 2)
    }
  })

  it('splits each triangle into 16 and keeps UV and FLAME topology consistent', () => {
    expect(r.faces.length).toBe(faces.length * 16)
    for (let i = 0; i < r.faces.length; i++) expect(r.vmapping[r.faces[i]]).toBe(r.flameFaces[i])
    expect(r.uv.every((x) => x >= 0 && x <= 1)).toBe(true)
  })

  it('is fast enough to run on every slider move', () => {
    const t0 = performance.now()
    for (let i = 0; i < 5; i++) refine(r, verts)
    expect((performance.now() - t0) / 5).toBeLessThan(60)
  })
})
