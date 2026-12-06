import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, Camera, CheckCircle2, Film, ImagePlus, Loader2, ShieldCheck, Sparkles, X, XCircle } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { checkPhoto, type ApiWarning, type CheckResult, type PhotoKind } from '@/lib/api'
import { cn } from '@/lib/utils'
import { PoseIcon } from './PoseIcon'

export interface UploadState {
  photos: Partial<Record<PhotoKind, File>>
  video?: File
}

interface SlotDef {
  kind: PhotoKind
  title: string
  instruction: string
  required: boolean
}

const SLOTS: SlotDef[] = [
  { kind: 'front', title: 'Ön', instruction: 'Kameraya düz bakın, yüzünüz nötr olsun.', required: true },
  { kind: 'right45', title: 'Sağ çapraz (45°)', instruction: 'Başınızı ~45° sola çevirin; sağ yanağınız görünsün.', required: true },
  { kind: 'left45', title: 'Sol çapraz (45°)', instruction: 'Başınızı ~45° sağa çevirin; sol yanağınız görünsün.', required: true },
  { kind: 'right90', title: 'Sağ profil (90°)', instruction: 'Tam yandan; sağ kulağınız kameraya dönük.', required: false },
  { kind: 'left90', title: 'Sol profil (90°)', instruction: 'Tam yandan; sol kulağınız kameraya dönük.', required: false },
  { kind: 'bottom', title: 'Alt açı (burun delikleri)', instruction: 'Çene altından yukarı; burun tabanı ve delikleri net görünsün.', required: false },
]

type SlotCheck = { state: 'checking' } | { state: 'done'; result: CheckResult } | { state: 'failed'; message: string }

function yawText(yaw: number | undefined) {
  if (yaw == null) return null
  const a = Math.round(Math.abs(yaw))
  if (a < 8) return 'Açı: önden'
  // Negative yaw means the camera sees the subject's right side.
  return `Açı: ${a}° ${yaw < 0 ? 'sağ' : 'sol'}`
}

function PhotoSlot({
  slot,
  file,
  check,
  onFile,
  onClear,
}: {
  slot: SlotDef
  file?: File
  check?: SlotCheck
  onFile: (f: File) => void
  onClear: () => void
}) {
  const input = useRef<HTMLInputElement>(null)
  const [url, setUrl] = useState<string>()
  const [previewFailed, setPreviewFailed] = useState(false)
  const [drag, setDrag] = useState(false)

  useEffect(() => {
    if (!file) return setUrl(undefined)
    const u = URL.createObjectURL(file)
    setUrl(u)
    setPreviewFailed(false)
    return () => URL.revokeObjectURL(u)
  }, [file])

  const warnings = check?.state === 'done' ? check.result.warnings : []
  const blocking = warnings.some((w) => w.blocking) || check?.state === 'failed'
  const ok = check?.state === 'done' && !blocking

  return (
    <div
      className={cn(
        'group relative flex flex-col overflow-hidden rounded-xl border bg-card transition-colors',
        drag && 'border-primary ring-2 ring-primary/30',
        blocking && 'border-destructive/60',
        ok && warnings.length === 0 && 'border-primary/50',
      )}
      onDragOver={(e) => {
        e.preventDefault()
        setDrag(true)
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDrag(false)
        const f = e.dataTransfer.files?.[0]
        if (f) onFile(f)
      }}
    >
      <button
        type="button"
        onClick={() => input.current?.click()}
        className="relative flex aspect-[4/5] w-full items-center justify-center bg-muted/40 outline-none focus-visible:ring-2 focus-visible:ring-ring"
        aria-label={`${slot.title} fotoğrafı seç`}
      >
        {file && url && !previewFailed ? (
          <img src={url} alt="" className="h-full w-full object-cover" onError={() => setPreviewFailed(true)} />
        ) : file ? (
          <div className="flex flex-col items-center gap-2 p-4 text-center text-xs text-muted-foreground">
            <ImagePlus className="size-6" />
            <span className="line-clamp-2 break-all">{file.name}</span>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-3 p-4 text-center">
            <PoseIcon kind={slot.kind} className="size-20" />
            <span className="text-xs text-muted-foreground">{slot.instruction}</span>
            <span className="inline-flex items-center gap-1 text-xs font-medium text-primary">
              <Camera className="size-3.5" /> Fotoğraf seç ya da sürükle
            </span>
          </div>
        )}
        {check?.state === 'checking' && (
          <div className="absolute inset-0 flex items-center justify-center bg-background/60 backdrop-blur-sm">
            <Loader2 className="size-6 animate-spin text-primary" />
          </div>
        )}
      </button>
      {file && (
        <Button
          size="icon-sm"
          variant="secondary"
          className="absolute top-2 right-2 opacity-90"
          onClick={onClear}
          aria-label="Fotoğrafı kaldır"
        >
          <X />
        </Button>
      )}
      <div className="flex flex-1 flex-col gap-1.5 p-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-sm font-medium">{slot.title}</span>
          {slot.required ? <Badge variant="secondary">Zorunlu</Badge> : <Badge variant="outline">İsteğe bağlı</Badge>}
        </div>
        {check?.state === 'done' && (
          <div className="flex items-center gap-1.5 text-xs">
            {blocking ? (
              <XCircle className="size-3.5 text-destructive" />
            ) : warnings.length ? (
              <AlertTriangle className="size-3.5 text-amber-400" />
            ) : (
              <CheckCircle2 className="size-3.5 text-primary" />
            )}
            <span className="text-muted-foreground">
              {yawText(check.result.yaw_deg) ?? (slot.required ? 'Yüz bulunamadı' : 'Fotoğraf alındı')}
            </span>
          </div>
        )}
        {check?.state === 'failed' && <p className="text-xs text-destructive">{check.message}</p>}
        {warnings.map((w) => (
          <p key={w.code} className={cn('text-xs leading-snug', w.blocking ? 'text-destructive' : 'text-amber-300/90')}>
            {w.message_tr.replace(/^[^:]+:\s*/, '')}
          </p>
        ))}
      </div>
      <input
        ref={input}
        type="file"
        accept="image/*,.heic,.heif"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) onFile(f)
          e.target.value = ''
        }}
      />
    </div>
  )
}

export function UploadScreen({
  initial,
  serverReady,
  error,
  onSubmit,
}: {
  initial: UploadState
  serverReady: boolean
  error?: { message: string; warnings: ApiWarning[] }
  onSubmit: (s: UploadState) => void
}) {
  const [photos, setPhotos] = useState(initial.photos)
  const [video, setVideo] = useState(initial.video)
  const [checks, setChecks] = useState<Partial<Record<PhotoKind, SlotCheck>>>({})
  const videoInput = useRef<HTMLInputElement>(null)

  const runCheck = (kind: PhotoKind, file: File) => {
    setChecks((c) => ({ ...c, [kind]: { state: 'checking' } }))
    checkPhoto(kind, file)
      .then((result) => setChecks((c) => ({ ...c, [kind]: { state: 'done', result } })))
      .catch((e: Error) => setChecks((c) => ({ ...c, [kind]: { state: 'failed', message: e.message } })))
  }

  useEffect(() => {
    for (const [kind, file] of Object.entries(initial.photos)) if (file) runCheck(kind as PhotoKind, file)
  }, [initial])

  const setPhoto = (kind: PhotoKind, file?: File) => {
    setPhotos((p) => ({ ...p, [kind]: file }))
    if (file) runCheck(kind, file)
    else setChecks((c) => ({ ...c, [kind]: undefined }))
  }

  const required = SLOTS.filter((s) => s.required)
  const missing = required.filter((s) => !photos[s.kind])
  const checking = Object.values(checks).some((c) => c?.state === 'checking')
  const blocked = SLOTS.some((s) => {
    const c = checks[s.kind]
    return photos[s.kind] && (c?.state === 'failed' || (c?.state === 'done' && c.result.warnings.some((w) => w.blocking)))
  })
  const canSubmit = missing.length === 0 && !blocked && !checking

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-8 px-4 py-8 md:py-12">
      <section className="flex flex-col gap-3">
        <Badge variant="outline" className="w-fit gap-1.5">
          <Sparkles className="size-3.5 text-primary" /> Kişiye özel 3D baş modeli
        </Badge>
        <h1 className="text-3xl font-semibold tracking-tight md:text-4xl">Üç fotoğraftan burnunuzun 3D simülasyonu</h1>
        <p className="max-w-2xl text-muted-foreground">
          Telefonla çektiğiniz önden ve iki yandan fotoğrafları yükleyin. Sistem yüzünüzün dokulu 3D modelini birkaç saniyede
          çıkarır; ardından burnunuzu milimetre ayarlı araçlarla düzenleyip önce/sonra karşılaştırabilirsiniz.
        </p>
      </section>

      {error && (
        <div className="rounded-xl border border-destructive/50 bg-destructive/10 p-4 text-sm">
          <p className="font-medium text-destructive">{error.message}</p>
          {error.warnings.length > 0 && (
            <ul className="mt-2 list-disc space-y-1 pl-5 text-muted-foreground">
              {error.warnings.map((w, i) => (
                <li key={i}>{w.message_tr}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      <section className="flex flex-col gap-3">
        <h2 className="text-sm font-medium tracking-wide text-muted-foreground uppercase">Zorunlu fotoğraflar</h2>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          {required.map((s) => (
            <PhotoSlot
              key={s.kind}
              slot={s}
              file={photos[s.kind]}
              check={checks[s.kind]}
              onFile={(f) => setPhoto(s.kind, f)}
              onClear={() => setPhoto(s.kind)}
            />
          ))}
        </div>
      </section>

      <section className="flex flex-col gap-3">
        <h2 className="text-sm font-medium tracking-wide text-muted-foreground uppercase">Benzerliği artırmak için (isteğe bağlı)</h2>
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          {SLOTS.filter((s) => !s.required).map((s) => (
            <PhotoSlot
              key={s.kind}
              slot={s}
              file={photos[s.kind]}
              check={checks[s.kind]}
              onFile={(f) => setPhoto(s.kind, f)}
              onClear={() => setPhoto(s.kind)}
            />
          ))}
          <div className="col-span-2 flex flex-col justify-between gap-3 rounded-xl border border-dashed bg-card/50 p-4">
            <div className="flex items-start gap-3">
              <Film className="mt-0.5 size-5 text-primary" />
              <div className="flex flex-col gap-1">
                <span className="text-sm font-medium">Kısa video (5–10 sn)</span>
                <span className="text-xs text-muted-foreground">
                  Başınızı yavaşça sağdan sola çevirdiğiniz bir video, eksik açıları tamamlamak için kullanılır.
                </span>
              </div>
            </div>
            {video ? (
              <div className="flex items-center justify-between gap-2 rounded-lg bg-muted/50 px-3 py-2 text-xs">
                <span className="truncate">{video.name}</span>
                <Button size="icon-xs" variant="ghost" onClick={() => setVideo(undefined)} aria-label="Videoyu kaldır">
                  <X />
                </Button>
              </div>
            ) : (
              <Button variant="outline" size="sm" className="w-fit" onClick={() => videoInput.current?.click()}>
                <Film /> Video seç
              </Button>
            )}
            <input
              ref={videoInput}
              type="file"
              accept="video/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) setVideo(f)
                e.target.value = ''
              }}
            />
          </div>
        </div>
      </section>

      <p className="flex items-start gap-2 text-xs text-muted-foreground md:hidden">
        <ShieldCheck className="mt-0.5 size-4 shrink-0 text-primary" />
        Fotoğraflar yalnızca bu bilgisayardaki sunucuda işlenir, internete yüklenmez ve paylaşılmaz.
      </p>

      <section className="sticky bottom-0 -mx-4 flex flex-col gap-3 border-t bg-background/85 px-4 py-4 backdrop-blur md:static md:mx-0 md:flex-row md:items-center md:justify-between md:border-0 md:bg-transparent md:p-0">
        <p className="hidden items-start gap-2 text-xs text-muted-foreground md:flex md:max-w-xl">
          <ShieldCheck className="mt-0.5 size-4 shrink-0 text-primary" />
          Fotoğraflar yalnızca bu bilgisayardaki sunucuda işlenir, internete yüklenmez ve paylaşılmaz. Modelinizi
          düzenleme ekranındaki “Verilerimi sil” ile istediğiniz an silebilirsiniz.
        </p>
        <div className="flex flex-col items-stretch gap-1 md:items-end">
          <Button size="lg" className="h-11 px-6 text-base" disabled={!canSubmit} onClick={() => onSubmit({ photos, video })}>
            3D modeli oluştur
          </Button>
          <span className="text-center text-xs text-muted-foreground md:text-right">
            {!serverReady
              ? 'Sunucu modelleri yüklüyor…'
              : missing.length
                ? `Eksik: ${missing.map((m) => m.title.split(' ')[0]).join(', ')}`
                : checking
                  ? 'Fotoğraflar kontrol ediliyor…'
                  : blocked
                    ? 'Kırmızı uyarılı fotoğrafı değiştirin.'
                    : 'Hazır'}
          </span>
        </div>
      </section>
    </div>
  )
}
