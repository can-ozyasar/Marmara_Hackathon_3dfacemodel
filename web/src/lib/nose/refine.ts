/**
 * Display tessellation of the FLAME mesh (1-to-4 split per level).
 * New points sit on the original edges, so the surface is the FLAME surface.
 * Original vertices stay where the fit put them.
 */

interface Level {
  nIn: number
  edges: Uint32Array
  faces: Uint32Array
}

export interface Refiner {
  levels: Level[]
  nOut: number
  /** Final triangles over refined FLAME-level vertices. */
  flameFaces: Uint32Array
  /** Final UV-split vertex -> refined FLAME-level vertex. */
  vmapping: Uint32Array
  uv: Float32Array
  /** Final triangles over UV-split vertices. */
  faces: Uint32Array
}

function splitLevel(n: number, faces: Uint32Array, uvFaces: Uint32Array, vmap: Uint32Array, uv: Float32Array) {
  const edgeId = new Map<number, number>()
  const edges: number[] = []
  const edge = (a: number, b: number) => {
    const key = a < b ? a * n + b : b * n + a
    let id = edgeId.get(key)
    if (id === undefined) {
      id = edges.length / 2
      edgeId.set(key, id)
      edges.push(a, b)
    }
    return n + id
  }
  const m = vmap.length
  const uvEdgeId = new Map<number, number>()
  const newVmap: number[] = Array.from(vmap)
  const newUv: number[] = Array.from(uv)
  const uvEdge = (a: number, b: number, flameMid: number) => {
    const key = a < b ? a * m + b : b * m + a
    let id = uvEdgeId.get(key)
    if (id === undefined) {
      id = newVmap.length
      uvEdgeId.set(key, id)
      newVmap.push(flameMid)
      newUv.push((uv[2 * a] + uv[2 * b]) / 2, (uv[2 * a + 1] + uv[2 * b + 1]) / 2)
    }
    return id
  }

  const outFaces = new Uint32Array(faces.length * 4)
  const outUvFaces = new Uint32Array(faces.length * 4)
  for (let f = 0; f < faces.length; f += 3) {
    const [a, b, c] = [faces[f], faces[f + 1], faces[f + 2]]
    const [ua, ub, uc] = [uvFaces[f], uvFaces[f + 1], uvFaces[f + 2]]
    const ab = edge(a, b)
    const bc = edge(b, c)
    const ca = edge(c, a)
    const uab = uvEdge(ua, ub, ab)
    const ubc = uvEdge(ub, uc, bc)
    const uca = uvEdge(uc, ua, ca)
    outFaces.set([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], f * 4)
    outUvFaces.set([ua, uab, uca, uab, ub, ubc, uca, ubc, uc, uab, ubc, uca], f * 4)
  }
  return {
    level: { nIn: n, edges: Uint32Array.from(edges), faces },
    n: n + edges.length / 2,
    faces: outFaces,
    uvFaces: outUvFaces,
    vmap: Uint32Array.from(newVmap),
    uv: Float32Array.from(newUv),
  }
}

export function buildRefiner(
  flameFaces: Uint32Array,
  nV: number,
  vmapping: Uint32Array,
  uv: Float32Array,
  uvFaces: Uint32Array,
  levels = 2,
): Refiner {
  let state = { n: nV, faces: flameFaces, uvFaces, vmap: vmapping, uv }
  const out: Level[] = []
  for (let i = 0; i < levels; i++) {
    const s = splitLevel(state.n, state.faces, state.uvFaces, state.vmap, state.uv)
    out.push(s.level)
    state = s
  }
  return { levels: out, nOut: state.n, flameFaces: state.faces, vmapping: state.vmap, uv: state.uv, faces: state.uvFaces }
}

export function refine(r: Refiner, pos: Float32Array): Float32Array {
  let cur = pos
  for (const lv of r.levels) {
    const nE = lv.edges.length / 2
    const next = new Float32Array((lv.nIn + nE) * 3)
    next.set(cur.subarray(0, lv.nIn * 3))
    for (let e = 0; e < nE; e++) {
      const a = 3 * lv.edges[2 * e]
      const b = 3 * lv.edges[2 * e + 1]
      const o = 3 * (lv.nIn + e)
      next[o] = (cur[a] + cur[b]) / 2
      next[o + 1] = (cur[a + 1] + cur[b + 1]) / 2
      next[o + 2] = (cur[a + 2] + cur[b + 2]) / 2
    }
    cur = next
  }
  return cur
}
