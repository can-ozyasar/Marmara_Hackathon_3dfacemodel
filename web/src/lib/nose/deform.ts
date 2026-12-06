import { TOOLS, type ToolId, type ToolValues } from './tools'

export type Vec3 = [number, number, number]

export interface MeshData {
  /** FLAME vertices in metres, flat xyz. */
  verts: Float32Array
  /** UV-split vertex -> FLAME vertex id. */
  vmapping: Uint32Array
  /** Per UV-split vertex, image convention (v grows downwards). */
  uv: Float32Array
  /** Triangles over UV-split vertices. */
  faces: Uint32Array
}

export interface TemplateData {
  anchors: Record<string, number>
  nose_region: number[]
  mirror: number[]
}

type Kind = 'translate' | 'width' | 'rotate' | 'length' | 'deviation'

interface ToolRig {
  kind: Kind
  /** Weight per affected vertex (same order as Rig.affected). */
  w: Float32Array
  dir?: Vec3
  x0?: number
}

export interface Rig {
  nV: number
  base: Float32Array
  flameFaces: Uint32Array
  anchors: Record<string, number>
  affected: Uint32Array
  mirror: Int32Array
  midX: number
  humpVertex: number
  pivot: Vec3
  dorsalNormal: Vec3
  axis: Vec3
  tools: Record<ToolId, ToolRig>
}

const REGION_RINGS = 4

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

function norm(a: Vec3): number {
  return Math.sqrt(dot(a, a))
}

function normalize(a: Vec3): Vec3 {
  const n = norm(a) || 1
  return [a[0] / n, a[1] / n, a[2] / n]
}

/** Vertex position in millimetres. */
export function pointMm(pos: Float32Array, i: number): Vec3 {
  return [pos[3 * i] * 1000, pos[3 * i + 1] * 1000, pos[3 * i + 2] * 1000]
}

export function flameFaces(mesh: MeshData): Uint32Array {
  const out = new Uint32Array(mesh.faces.length)
  for (let i = 0; i < out.length; i++) out[i] = mesh.vmapping[mesh.faces[i]]
  return out
}

function adjacency(faces: Uint32Array, nV: number): number[][] {
  const adj: Set<number>[] = Array.from({ length: nV }, () => new Set<number>())
  for (let f = 0; f < faces.length; f += 3) {
    const a = faces[f]
    const b = faces[f + 1]
    const c = faces[f + 2]
    adj[a].add(b).add(c)
    adj[b].add(a).add(c)
    adj[c].add(a).add(b)
  }
  return adj.map((s) => [...s])
}

interface RadialSpec {
  anchors: string[]
  rIn: number
  rOut: number
  scale?: Vec3
  lipGuard?: boolean
}

// Wide, gently decaying fields: soft tissue spreads a change over centimetres, not millimetres.
const RADIAL: Partial<Record<ToolId, RadialSpec>> = {
  tip_projection: { anchors: ['pronasale', 'tip_L', 'tip_R'], rIn: 3, rOut: 18, lipGuard: true },
  tip_rotation: {
    anchors: ['pronasale', 'columella_mid', 'tip_L', 'tip_R'],
    rIn: 4,
    rOut: 18,
    lipGuard: true,
  },
  tip_width: { anchors: ['tip_L', 'tip_R'], rIn: 2, rOut: 12, lipGuard: true },
  alar_base_width: { anchors: ['alar_base_L', 'alar_base_R'], rIn: 2.5, rOut: 14, lipGuard: true },
  columella_show: { anchors: ['columella_mid'], rIn: 1.5, rOut: 9, scale: [1.3, 1, 1] },
  alar_flare: { anchors: ['alare_L', 'alare_R'], rIn: 2, rOut: 11, lipGuard: true },
}

/** C2-continuous step: no visible crease where a field starts or ends. */
function smootherstep(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)))
  return t * t * t * (t * (t * 6 - 15) + 10)
}

/** 1 at `peak`, falling smoothly to 0 at `lo` and `hi`. */
function bump(x: number, lo: number, peak: number, hi: number): number {
  if (x <= peak) return smootherstep(lo, peak, x)
  return 1 - smootherstep(peak, hi, x)
}

const SMOOTH_ITERS = 6

/** Jacobi averaging over the mesh; vertices outside the affected set stay fixed at 0. */
function smoothField(w: Float32Array, nbrs: Int32Array[], iters = SMOOTH_ITERS): Float32Array {
  let cur = w
  for (let it = 0; it < iters; it++) {
    const next = new Float32Array(cur.length)
    for (let k = 0; k < cur.length; k++) {
      const n = nbrs[k]
      let s = 0
      for (let j = 0; j < n.length; j++) s += n[j] >= 0 ? cur[n[j]] : 0
      next[k] = n.length ? 0.5 * cur[k] + (0.5 * s) / n.length : cur[k]
    }
    cur = next
  }
  return cur
}

export function buildRig(mesh: MeshData, template: TemplateData): Rig {
  const nV = mesh.verts.length / 3
  const faces = flameFaces(mesh)
  const adj = adjacency(faces, nV)
  const A = template.anchors
  const P = (name: string) => pointMm(mesh.verts, A[name])

  const ring = new Map<number, number>()
  for (const v of template.nose_region) ring.set(v, 0)
  let frontier = [...template.nose_region]
  for (let r = 1; r <= REGION_RINGS; r++) {
    const next: number[] = []
    for (const v of frontier)
      for (const n of adj[v])
        if (!ring.has(n) && n < template.mirror.length) {
          ring.set(n, r)
          next.push(n)
        }
    frontier = next
  }
  const affected = Uint32Array.from([...ring.keys()].sort((a, b) => a - b))
  const local = new Map<number, number>()
  affected.forEach((v, k) => local.set(v, k))
  const nbrs = Array.from(affected, (v) => Int32Array.from(adj[v], (n) => local.get(n) ?? -1))
  const regionW = Float32Array.from(affected, (v) => 1 - smootherstep(0, REGION_RINGS + 1, ring.get(v)!))

  const nasion = P('nasion')
  const pronasale = P('pronasale')
  const subnasale = P('subnasale')
  const axis = normalize(sub(pronasale, nasion))
  const noseLen = norm(sub(pronasale, nasion))
  // In the sagittal plane, perpendicular to the nasion-tip axis and pointing forward.
  const dorsalNormal = normalize([0, axis[2], -axis[1]])
  const midline = ['nasion', 'rhinion', 'supratip', 'pronasale', 'columella_mid', 'subnasale']
  const midX = midline.reduce((s, n) => s + P(n)[0], 0) / midline.length

  const pts = Array.from(affected, (v) => pointMm(mesh.verts, v))
  const tOf = (p: Vec3) => dot(sub(p, nasion), axis) / noseLen
  const ts = pts.map(tOf)
  const lat = pts.map((p) => Math.abs(p[0] - midX))
  const lipGuard = pts.map((p) => smootherstep(subnasale[1] - 6, subnasale[1], p[1]))
  // Lengthening drops the tip; the columella base stays mostly where it is.
  const lengthGuard = pts.map((p) => smootherstep(subnasale[1] - 7, subnasale[1] + 7, p[1]))

  // The person's own hump: the dorsal midline point standing furthest above the nasion-tip line.
  let humpVertex = A.rhinion
  let humpT = tOf(P('rhinion'))
  let best = -Infinity
  pts.forEach((p, k) => {
    if (lat[k] > 2.5 || ts[k] < 0.2 || ts[k] > 0.6) return
    const h = dot(sub(p, nasion), dorsalNormal)
    if (h > best) {
      best = h
      humpVertex = affected[k]
      humpT = ts[k]
    }
  })
  humpT = Math.min(0.55, Math.max(0.3, humpT))
  const supratipT = tOf(P('supratip'))

  const radial = (spec: RadialSpec): Float32Array => {
    const centres = spec.anchors.map(P)
    const s = spec.scale ?? [1, 1, 1]
    return Float32Array.from(pts, (p, k) => {
      let d = Infinity
      for (const c of centres) {
        const dx = (p[0] - c[0]) / s[0]
        const dy = (p[1] - c[1]) / s[1]
        const dz = (p[2] - c[2]) / s[2]
        d = Math.min(d, Math.sqrt(dx * dx + dy * dy + dz * dz))
      }
      const g = spec.lipGuard ? lipGuard[k] : 1
      return (1 - smootherstep(spec.rIn, spec.rOut, d)) * regionW[k] * g
    })
  }

  /** Smooths a field over the mesh, then rescales so the measured anchors move exactly as asked. */
  const finish = (w: Float32Array, anchorVerts: number[], fixedVert?: number, iters = SMOOTH_ITERS): Float32Array => {
    const sm = smoothField(w, nbrs, iters)
    const fixed = fixedVert === undefined ? 0 : sm[local.get(fixedVert)!]
    const ref = anchorVerts.reduce((s, v) => s + sm[local.get(v)!], 0) / anchorVerts.length - fixed
    const k = ref > 1e-6 ? 1 / ref : 1
    return sm.map((x) => Math.min(1.2, x * k))
  }

  const halfWidth = (l: string, r: string) => Math.min(Math.abs(P(l)[0] - midX), Math.abs(P(r)[0] - midX))
  const alarHalf = halfWidth('alare_L', 'alare_R')

  // Dorsal fields follow the nose axis: the radix stays put, the change peaks on the hump
  // and fades out before the tip lobule, like a real hump reduction.
  const humpW = Float32Array.from(pts, (_, k) =>
    bump(ts[k], 0.15, humpT, 0.92) * (1 - smootherstep(3, 15, lat[k])) * regionW[k],
  )
  const supratipW = Float32Array.from(pts, (_, k) =>
    bump(ts[k], supratipT - 0.38, supratipT, Math.min(1.05, supratipT + 0.28)) *
      (1 - smootherstep(3, 14, lat[k])) *
      regionW[k],
  )
  const radixW = Float32Array.from(pts, (_, k) =>
    bump(ts[k], -0.4, 0, 0.5) * (1 - smootherstep(4, 17, lat[k])) * regionW[k],
  )
  const dorsumWidthW = Float32Array.from(pts, (_, k) =>
    bump(ts[k], 0.0, 0.45, 0.95) * (1 - smootherstep(9, 17, lat[k])) * regionW[k],
  )
  const lengthW = Float32Array.from(pts, (_, k) => {
    const lateral = 1 - smootherstep(alarHalf - 2, alarHalf + 10, lat[k])
    return smootherstep(0.05, 1, ts[k]) * lateral * regionW[k] * lengthGuard[k]
  })

  const tools: Record<ToolId, ToolRig> = {
    dorsum_hump: { kind: 'translate', w: finish(humpW, [humpVertex], undefined, 3), dir: dorsalNormal },
    tip_projection: { kind: 'translate', w: finish(radial(RADIAL.tip_projection!), [A.pronasale]), dir: [0, 0, 1] },
    tip_rotation: { kind: 'rotate', w: finish(radial(RADIAL.tip_rotation!), [A.pronasale]) },
    tip_width: {
      kind: 'width',
      w: finish(radial(RADIAL.tip_width!), [A.tip_L, A.tip_R]),
      x0: halfWidth('tip_L', 'tip_R'),
    },
    alar_base_width: {
      kind: 'width',
      w: finish(radial(RADIAL.alar_base_width!), [A.alar_base_L, A.alar_base_R]),
      x0: halfWidth('alar_base_L', 'alar_base_R'),
    },
    dorsum_width: {
      kind: 'width',
      w: finish(dorsumWidthW, [A.dorsum_L, A.dorsum_R]),
      x0: halfWidth('dorsum_L', 'dorsum_R'),
    },
    radix: { kind: 'translate', w: finish(radixW, [A.nasion]), dir: [0, 0, 1] },
    nose_length: { kind: 'length', w: finish(lengthW, [A.pronasale], A.nasion), dir: axis },
    columella_show: { kind: 'translate', w: finish(radial(RADIAL.columella_show!), [A.columella_mid]), dir: [0, -1, 0] },
    alar_flare: {
      kind: 'width',
      w: finish(radial(RADIAL.alar_flare!), [A.alare_L, A.alare_R]),
      x0: halfWidth('alare_L', 'alare_R'),
    },
    deviation: { kind: 'deviation', w: smoothField(regionW, nbrs, 2) },
    supratip: { kind: 'translate', w: finish(supratipW, [A.supratip]), dir: dorsalNormal },
  }

  return {
    nV,
    base: mesh.verts,
    flameFaces: faces,
    anchors: A,
    affected,
    mirror: Int32Array.from(template.mirror),
    midX,
    humpVertex,
    pivot: subnasale,
    dorsalNormal,
    axis,
    tools,
  }
}

/** Applies all tool values to the base mesh; returns FLAME vertices in metres. */
export function deform(rig: Rig, values: ToolValues): Float32Array {
  const out = rig.base.slice()
  const active = TOOLS.filter((t) => values[t.id] !== 0)
  if (active.length === 0) return out
  const { affected, base, midX, pivot, mirror } = rig

  for (let k = 0; k < affected.length; k++) {
    const vi = affected[k]
    const p = pointMm(base, vi)
    let dx = 0
    let dy = 0
    let dz = 0
    for (const t of active) {
      const tr = rig.tools[t.id]
      const w = tr.w[k]
      if (w === 0) continue
      const v = values[t.id]
      switch (tr.kind) {
        case 'translate':
        case 'length': {
          const d = tr.dir!
          dx += v * w * d[0]
          dy += v * w * d[1]
          dz += v * w * d[2]
          break
        }
        case 'width': {
          const s = Math.max(-1, Math.min(1, (p[0] - midX) / tr.x0!))
          dx += (v / 2) * w * s
          break
        }
        case 'rotate': {
          // Positive values lift the tip, i.e. a negative rotation about +x.
          const a = (-v * w * Math.PI) / 180
          const ry = p[1] - pivot[1]
          const rz = p[2] - pivot[2]
          const c = Math.cos(a)
          const s = Math.sin(a)
          dy += ry * c - rz * s - ry
          dz += ry * s + rz * c - rz
          break
        }
        case 'deviation': {
          const q = pointMm(base, mirror[vi])
          const f = (v / 100) * w
          // Target: average of the point and its mirrored partner.
          dx += f * (0.5 * (p[0] + (2 * midX - q[0])) - p[0])
          dy += f * (0.5 * (p[1] + q[1]) - p[1])
          dz += f * (0.5 * (p[2] + q[2]) - p[2])
          break
        }
      }
    }
    out[3 * vi] += dx / 1000
    out[3 * vi + 1] += dy / 1000
    out[3 * vi + 2] += dz / 1000
  }
  return out
}

/** Area-weighted vertex normals over the FLAME topology (no UV seams). */
export function vertexNormals(pos: Float32Array, faces: Uint32Array): Float32Array {
  const n = new Float32Array(pos.length)
  for (let f = 0; f < faces.length; f += 3) {
    const a = 3 * faces[f]
    const b = 3 * faces[f + 1]
    const c = 3 * faces[f + 2]
    const e1x = pos[b] - pos[a]
    const e1y = pos[b + 1] - pos[a + 1]
    const e1z = pos[b + 2] - pos[a + 2]
    const e2x = pos[c] - pos[a]
    const e2y = pos[c + 1] - pos[a + 1]
    const e2z = pos[c + 2] - pos[a + 2]
    const nx = e1y * e2z - e1z * e2y
    const ny = e1z * e2x - e1x * e2z
    const nz = e1x * e2y - e1y * e2x
    for (const i of [a, b, c]) {
      n[i] += nx
      n[i + 1] += ny
      n[i + 2] += nz
    }
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1
    n[i] /= l
    n[i + 1] /= l
    n[i + 2] /= l
  }
  return n
}

/** Per-vertex displacement magnitude in millimetres. */
export function displacementMm(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length / 3)
  for (let i = 0; i < out.length; i++)
    out[i] = Math.hypot(b[3 * i] - a[3 * i], b[3 * i + 1] - a[3 * i + 1], b[3 * i + 2] - a[3 * i + 2]) * 1000
  return out
}

/** The quantity each tool controls, in the tool's unit, so a slider value is a measurable change. */
export function toolMeasure(rig: Rig, pos: Float32Array, id: ToolId): number {
  const A = rig.anchors
  const P = (n: string) => pointMm(pos, A[n])
  const xDist = (l: string, r: string) => Math.abs(P(l)[0] - P(r)[0])
  switch (id) {
    case 'dorsum_hump':
      return dot(pointMm(pos, rig.humpVertex), rig.dorsalNormal)
    case 'tip_projection':
      return P('pronasale')[2]
    case 'tip_rotation': {
      const d = sub(P('pronasale'), P('subnasale'))
      return (Math.atan2(d[1], d[2]) * 180) / Math.PI
    }
    case 'tip_width':
      return xDist('tip_L', 'tip_R')
    case 'alar_base_width':
      return xDist('alar_base_L', 'alar_base_R')
    case 'dorsum_width':
      return xDist('dorsum_L', 'dorsum_R')
    case 'radix':
      return P('nasion')[2]
    case 'nose_length':
      return norm(sub(P('pronasale'), P('nasion')))
    case 'columella_show':
      return -P('columella_mid')[1]
    case 'alar_flare':
      return xDist('alare_L', 'alare_R')
    case 'deviation':
      return asymmetryMm(rig, pos)
    case 'supratip':
      return dot(P('supratip'), rig.dorsalNormal)
  }
}

/** Mean distance between each nose vertex and its mirrored partner. */
export function asymmetryMm(rig: Rig, pos: Float32Array): number {
  let s = 0
  let n = 0
  rig.affected.forEach((vi, k) => {
    if (rig.tools.deviation.w[k] < 1) return
    const p = pointMm(pos, vi)
    const q = pointMm(pos, rig.mirror[vi])
    s += Math.hypot(p[0] - (2 * rig.midX - q[0]), p[1] - q[1], p[2] - q[2])
    n++
  })
  return n ? s / n : 0
}

export interface Measurement {
  id: string
  label: string
  unit: 'mm' | '°'
  value: number
  /** Anchor names drawn as a polyline in the viewer. */
  line: string[]
}

function angleYZ(a: Vec3, o: Vec3, b: Vec3): number {
  const u = [a[1] - o[1], a[2] - o[2]]
  const v = [b[1] - o[1], b[2] - o[2]]
  const c = (u[0] * v[0] + u[1] * v[1]) / (Math.hypot(u[0], u[1]) * Math.hypot(v[0], v[1]))
  return (Math.acos(Math.max(-1, Math.min(1, c))) * 180) / Math.PI
}

/** Clinical measurements shown in the comparison panel and drawn as lines. */
export function measurements(rig: Rig, pos: Float32Array): Measurement[] {
  const P = (n: string) => pointMm(pos, rig.anchors[n])
  const alarZ = (P('alar_base_L')[2] + P('alar_base_R')[2]) / 2
  return [
    {
      id: 'length',
      label: 'Burun uzunluğu',
      unit: 'mm',
      value: norm(sub(P('pronasale'), P('nasion'))),
      line: ['nasion', 'pronasale'],
    },
    {
      id: 'projection',
      label: 'Uç çıkıklığı (kanat tabanından)',
      unit: 'mm',
      value: P('pronasale')[2] - alarZ,
      line: ['subnasale', 'pronasale'],
    },
    {
      id: 'nasolabial',
      label: 'Nazolabial açı',
      unit: '°',
      value: angleYZ(P('columella_mid'), P('subnasale'), P('labrale_superius')),
      line: ['columella_mid', 'subnasale', 'labrale_superius'],
    },
    {
      id: 'nasofrontal',
      label: 'Nazofrontal açı',
      unit: '°',
      value: angleYZ(P('glabella'), P('nasion'), P('rhinion')),
      line: ['glabella', 'nasion', 'rhinion'],
    },
    {
      id: 'alar_base',
      label: 'Kanat tabanı genişliği',
      unit: 'mm',
      value: Math.abs(P('alar_base_L')[0] - P('alar_base_R')[0]),
      line: ['alar_base_L', 'alar_base_R'],
    },
    {
      id: 'tip_width',
      label: 'Uç genişliği',
      unit: 'mm',
      value: Math.abs(P('tip_L')[0] - P('tip_R')[0]),
      line: ['tip_L', 'tip_R'],
    },
  ]
}
