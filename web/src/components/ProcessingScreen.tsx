import { useEffect, useState } from 'react'
import { Check, Loader2, Timer } from 'lucide-react'
import { Progress } from '@/components/ui/progress'
import type { JobStatus } from '@/lib/api'
import { cn } from '@/lib/utils'
import { formatSeconds } from '@/lib/format'

const STEPS = [
  { id: 'kalite', label: 'Fotoğraflar kontrol ediliyor', detail: 'Yüz noktaları, açı, netlik ve ışık' },
  { id: 'cekirdek', label: '3D kafa fotoğraflara oturtuluyor', detail: 'Şekil, kamera açıları ve burun silueti' },
  { id: 'doku', label: 'Ten dokusu çıkarılıyor', detail: 'Üç görüntüden renk birleştirme' },
  { id: 'disa_aktarma', label: 'Model kaydediliyor', detail: 'GLB, OBJ ve doku dosyaları' },
]

export function ProcessingScreen({ status, startedAt }: { status?: JobStatus; startedAt: number }) {
  const [now, setNow] = useState(() => performance.now())
  useEffect(() => {
    const id = setInterval(() => setNow(performance.now()), 100)
    return () => clearInterval(id)
  }, [])
  const elapsed = (now - startedAt) / 1000
  const activeIdx = status ? Math.max(0, STEPS.findIndex((s) => s.id === status.stage)) : 0
  const queued = status?.status === 'queued'

  return (
    <div className="mx-auto flex w-full max-w-xl flex-1 flex-col justify-center gap-8 px-4 py-12">
      <div className="flex flex-col items-center gap-2 text-center">
        <span className="flex items-center gap-2 text-sm text-muted-foreground">
          <Timer className="size-4" /> Geçen süre
        </span>
        <span className="font-mono text-5xl font-semibold tabular-nums">{formatSeconds(elapsed)}</span>
        <span className="text-sm text-muted-foreground">
          {queued ? 'Sırada bekleniyor…' : (status?.stage_tr ?? 'Fotoğraflar gönderiliyor…')}
        </span>
      </div>
      <Progress value={Math.round((status?.progress ?? 0.02) * 100)} />
      <ol className="flex flex-col gap-3">
        {STEPS.map((s, i) => {
          const done = i < activeIdx || status?.status === 'done'
          const active = i === activeIdx && !done && !queued
          return (
            <li
              key={s.id}
              className={cn(
                'flex items-start gap-3 rounded-lg border p-3 transition-colors',
                active ? 'border-primary/50 bg-primary/5' : 'border-transparent',
                !done && !active && 'opacity-50',
              )}
            >
              <span
                className={cn(
                  'mt-0.5 flex size-6 shrink-0 items-center justify-center rounded-full border text-xs',
                  done && 'border-primary bg-primary text-primary-foreground',
                )}
              >
                {done ? <Check className="size-3.5" /> : active ? <Loader2 className="size-3.5 animate-spin" /> : i + 1}
              </span>
              <div className="flex flex-col">
                <span className="text-sm font-medium">{s.label}</span>
                <span className="text-xs text-muted-foreground">{s.detail}</span>
              </div>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
