import type { MeshData, TemplateData } from './nose/deform'

export type PhotoKind = 'front' | 'right45' | 'left45' | 'right90' | 'left90' | 'bottom'

export interface ApiWarning {
  code: string
  image: string
  message_tr: string
  blocking: boolean
}

export interface CheckResult {
  ok: boolean
  yaw_deg?: number
  warnings: ApiWarning[]
}

export interface JobMeta {
  core: string
  model: string
  timings_s: Record<string, number>
  scale?: { ipd_mm?: number; factor?: number; clamped?: boolean }
  views?: { name: string; kind: string; yaw_deg?: number }[]
  [k: string]: unknown
}

export interface JobStatus {
  id: string
  status: 'queued' | 'running' | 'done' | 'error'
  stage: string
  stage_tr: string
  progress: number
  elapsed_s: number
  warnings: ApiWarning[]
  error: string | null
  meta: JobMeta | null
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Sunucu hatası (${res.status})`
    try {
      const body = await res.json()
      if (typeof body.detail === 'string') detail = body.detail
      else if (body.detail?.message_tr) detail = body.detail.message_tr
      else if (Array.isArray(body.detail?.warnings)) detail = body.detail.warnings.map((w: ApiWarning) => w.message_tr).join(' ')
    } catch {
      /* not JSON */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export async function health(): Promise<{ ready: boolean; queued: number }> {
  return json(await fetch('/api/health'))
}

export async function checkPhoto(kind: PhotoKind, file: File): Promise<CheckResult> {
  const body = new FormData()
  body.append('kind', kind)
  body.append('image', file)
  return json(await fetch('/api/check', { method: 'POST', body }))
}

export async function startReconstruction(photos: Partial<Record<PhotoKind, File>>, video?: File): Promise<string> {
  const body = new FormData()
  for (const [kind, file] of Object.entries(photos)) if (file) body.append(kind, file)
  if (video) body.append('video', video)
  const res = await json<{ job_id: string }>(await fetch('/api/reconstruct', { method: 'POST', body }))
  return res.job_id
}

export async function jobStatus(id: string): Promise<JobStatus> {
  return json(await fetch(`/api/jobs/${id}`))
}

export async function deleteJob(id: string): Promise<void> {
  await fetch(`/api/jobs/${id}`, { method: 'DELETE' })
}

export const jobFile = (id: string, name: string) => `/api/jobs/${id}/${name}`

export async function loadMesh(id: string): Promise<MeshData> {
  const d = await json<{ verts: number[]; vmapping: number[]; uv: number[]; faces: number[] }>(
    await fetch(jobFile(id, 'mesh.json')),
  )
  return {
    verts: Float32Array.from(d.verts),
    vmapping: Uint32Array.from(d.vmapping),
    uv: Float32Array.from(d.uv),
    faces: Uint32Array.from(d.faces),
  }
}

export async function loadTemplate(): Promise<TemplateData> {
  return json(await fetch('/api/template'))
}
