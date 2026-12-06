import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { Toaster } from '@/components/ui/sonner'
import { TooltipProvider } from '@/components/ui/tooltip'
import { UploadScreen, type UploadState } from '@/components/UploadScreen'
import { ProcessingScreen } from '@/components/ProcessingScreen'
import { Editor } from '@/components/Editor'
import {
  deleteJob,
  health,
  jobStatus,
  loadMesh,
  loadTemplate,
  startReconstruction,
  type ApiWarning,
  type JobStatus,
} from '@/lib/api'
import type { MeshData, TemplateData } from '@/lib/nose/deform'

type Screen =
  | { name: 'upload'; error?: { message: string; warnings: ApiWarning[] } }
  | { name: 'processing'; startedAt: number; jobId?: string; status?: JobStatus }
  | { name: 'editor'; job: JobStatus; mesh: MeshData; template: TemplateData }

function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <svg viewBox="0 0 32 32" className="size-8" aria-hidden>
        <rect width="32" height="32" rx="8" className="fill-card stroke-border" />
        <path
          d="M14 6c0 6-5 12-5 16 0 2 2 3 4 3h3c2 0 3-1 3-2"
          fill="none"
          className="stroke-primary"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
      <div className="flex flex-col leading-tight">
        <span className="font-semibold">Burun3D</span>
        <span className="text-[11px] text-muted-foreground">Fotoğraftan 3D burun simülasyonu</span>
      </div>
    </div>
  )
}

export default function App() {
  const [screen, setScreen] = useState<Screen>({ name: 'upload' })
  const [upload, setUpload] = useState<UploadState>({ photos: {} })
  const [serverReady, setServerReady] = useState(false)
  const [serverDown, setServerDown] = useState(false)
  const pollRef = useRef<number | undefined>(undefined)

  useEffect(() => {
    let stop = false
    const tick = async () => {
      try {
        const h = await health()
        setServerDown(false)
        setServerReady(h.ready)
        if (h.ready) return
      } catch {
        setServerDown(true)
      }
      if (!stop) setTimeout(tick, 1500)
    }
    tick()
    return () => {
      stop = true
    }
  }, [])

  useEffect(() => () => clearTimeout(pollRef.current), [])

  const submit = async (state: UploadState) => {
    setUpload(state)
    const startedAt = performance.now()
    setScreen({ name: 'processing', startedAt })
    try {
      const jobId = await startReconstruction(state.photos, state.video)
      const templateP = loadTemplate()
      const poll = async () => {
        let status: JobStatus
        try {
          status = await jobStatus(jobId)
        } catch {
          pollRef.current = window.setTimeout(poll, 1000)
          return
        }
        if (status.status === 'done') {
          const [mesh, template] = await Promise.all([loadMesh(jobId), templateP])
          setScreen({ name: 'editor', job: status, mesh, template })
          toast.success(`3D model ${status.elapsed_s.toFixed(1).replace('.', ',')} saniyede hazırlandı.`)
          return
        }
        if (status.status === 'error') {
          setScreen({
            name: 'upload',
            error: { message: status.error ?? 'Model üretilemedi.', warnings: status.warnings.filter((w) => w.blocking) },
          })
          return
        }
        setScreen((s) => (s.name === 'processing' ? { ...s, jobId, status } : s))
        pollRef.current = window.setTimeout(poll, 400)
      }
      poll()
    } catch (e) {
      setScreen({ name: 'upload', error: { message: (e as Error).message, warnings: [] } })
    }
  }

  const removeData = async () => {
    if (screen.name !== 'editor') return
    await deleteJob(screen.job.id)
    setUpload({ photos: {} })
    setScreen({ name: 'upload' })
    toast.success('Fotoğraflarınız ve modeliniz sunucudan silindi.')
  }

  return (
    <TooltipProvider>
      <div className="flex h-dvh flex-col">
        <header className="flex shrink-0 items-center justify-between gap-3 border-b px-4 py-2.5">
          <Logo />
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <span
              className={
                serverDown ? 'size-2 rounded-full bg-destructive' : serverReady ? 'size-2 rounded-full bg-primary' : 'size-2 animate-pulse rounded-full bg-amber-400'
              }
            />
            <span className="hidden sm:inline">
              {serverDown ? 'Sunucuya ulaşılamıyor' : serverReady ? 'Sunucu hazır' : 'Modeller yükleniyor'}
            </span>
          </div>
        </header>
        <main className={screen.name === 'editor' ? 'flex min-h-0 flex-1 flex-col overflow-y-auto lg:overflow-hidden' : 'flex flex-1 flex-col overflow-y-auto'}>
          {screen.name === 'upload' && (
            <UploadScreen initial={upload} serverReady={serverReady} error={screen.error} onSubmit={submit} />
          )}
          {screen.name === 'processing' && <ProcessingScreen status={screen.status} startedAt={screen.startedAt} />}
          {screen.name === 'editor' && (
            <Editor
              job={screen.job}
              mesh={screen.mesh}
              template={screen.template}
              onNew={() => setScreen({ name: 'upload' })}
              onDelete={removeData}
            />
          )}
        </main>
      </div>
      <Toaster position="top-center" />
    </TooltipProvider>
  )
}
