import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  Columns2,
  Download,
  FileJson,
  Flame,
  ImageDown,
  Loader2,
  PencilRuler,
  Redo2,
  RotateCcw,
  Ruler,
  ScanFace,
  SplitSquareHorizontal,
  Trash2,
  Undo2,
  Upload,
  ZoomIn,
} from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Switch } from '@/components/ui/switch'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { jobFile, type JobStatus } from '@/lib/api'
import { buildRig, deform, measurements, type MeshData, type TemplateData } from '@/lib/nose/deform'
import { TOOLS, TOOL_BY_ID, formatValue, zeroValues, type ToolId, type ToolValues } from '@/lib/nose/tools'
import { VIEWS, type ViewName } from '@/lib/nose/views'
import { buildSheet } from '@/lib/sheet'
import { historyReducer, initialHistory, type HistoryAction } from '@/lib/history'
import { NoseViewer, type CompareMode, type Zoom } from '@/lib/viewer'
import { cn } from '@/lib/utils'
import { ToolSlider } from './ToolSlider'
import { formatSeconds } from '@/lib/format'

function download(href: string, filename: string) {
  const a = document.createElement('a')
  a.href = href
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
}

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  download(url, filename)
  setTimeout(() => URL.revokeObjectURL(url), 2000)
}

function speedTier(s: number) {
  if (s < 60) return '1 dakikanın altında'
  if (s < 180) return '3 dakikanın altında'
  if (s < 300) return '5 dakikanın altında'
  return null
}

export function Editor({
  job,
  mesh,
  template,
  onNew,
  onDelete,
}: {
  job: JobStatus
  mesh: MeshData
  template: TemplateData
  onNew: () => void
  onDelete: () => void
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const stageRef = useRef<HTMLDivElement>(null)
  const viewerRef = useRef<NoseViewer | null>(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<string>()

  const rig = useMemo(() => buildRig(mesh, template), [mesh, template])
  const [history, setHistory] = useState(initialHistory)
  const historyRef = useRef(history)
  const [values, setValues] = useState<ToolValues>(zeroValues)
  const [activeTool, setActiveTool] = useState<ToolId | null>(null)
  const [view, setView] = useState<ViewName>('front')
  const [zoom, setZoom] = useState<Zoom>('face')
  const [mode, setMode] = useState<CompareMode>('edit')
  const [split, setSplit] = useState(0.5)
  const [heatmap, setHeatmap] = useState(false)
  const [showLines, setShowLines] = useState(false)
  const [busy, setBusy] = useState<string | null>(null)

  useEffect(() => {
    const viewer = new NoseViewer(containerRef.current!)
    viewerRef.current = viewer
    viewer
      .load(mesh, rig, jobFile(job.id, 'texture.png'))
      .then(() => setLoading(false))
      .catch(() => setLoadError('3D model yüklenemedi. Sayfayı yenileyip tekrar deneyin.'))
    return () => {
      viewer.dispose()
      viewerRef.current = null
    }
  }, [mesh, rig, job.id])

  const afterPositions = useMemo(() => deform(rig, values), [rig, values])
  const before = useMemo(() => measurements(rig, rig.base), [rig])
  const after = useMemo(() => measurements(rig, afterPositions), [rig, afterPositions])

  useEffect(() => {
    const v = viewerRef.current
    if (!v || loading) return
    v.setAfter(afterPositions)
    v.setMeasureLines(showLines ? after.map((m) => m.line) : null)
  }, [afterPositions, after, showLines, loading])

  useEffect(() => {
    const v = viewerRef.current
    if (!v) return
    v.mode = mode
    v.split = split
  }, [mode, split])

  useEffect(() => {
    viewerRef.current?.setHeatmap(heatmap)
  }, [heatmap, loading])

  const goTo = useCallback((name: ViewName, z: Zoom) => {
    setView(name)
    setZoom(z)
    viewerRef.current?.goToView(name, z)
  }, [])

  const focusTool = (id: ToolId) => {
    if (activeTool === id) return
    setActiveTool(id)
    goTo(TOOL_BY_ID[id].view, 'nose')
  }

  const dispatch = useCallback((a: HistoryAction) => {
    const h = historyReducer(historyRef.current, a)
    historyRef.current = h
    setHistory(h)
    setValues(h.present)
  }, [])
  const commit = useCallback((next: ToolValues) => dispatch({ type: 'commit', values: next }), [dispatch])
  const commitTool = (id: ToolId, v: number) => commit({ ...historyRef.current.present, ...values, [id]: v })
  const undo = useCallback(() => dispatch({ type: 'undo' }), [dispatch])
  const redo = useCallback(() => dispatch({ type: 'redo' }), [dispatch])

  const reset = () => commit(zeroValues())

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return
      const mod = e.ctrlKey || e.metaKey
      if (mod && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) redo()
        else undo()
      } else if (mod && e.key.toLowerCase() === 'y') {
        e.preventDefault()
        redo()
      } else if (!mod && /^[1-6]$/.test(e.key)) {
        goTo(VIEWS[Number(e.key) - 1].id, zoom)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [undo, redo, goTo, zoom])

  const changes = TOOLS.filter((t) => values[t.id] !== 0)
  const generated = job.elapsed_s
  const tier = speedTier(generated)

  const changesJson = () => ({
    version: 1,
    created_at: new Date().toISOString(),
    model: {
      job_id: job.id,
      source: job.meta?.model ?? null,
      generated_in_s: generated,
      original_files: ['model.glb', 'model_obj.zip'],
    },
    units: { length: 'mm', angle: 'deg', ratio: '%' },
    changes: changes.map((t) => ({ tool: t.id, label: t.label, value: values[t.id], unit: t.unit === '°' ? 'deg' : t.unit })),
    all_tools: Object.fromEntries(TOOLS.map((t) => [t.id, values[t.id]])),
    measurements: before.map((m, i) => ({
      id: m.id,
      label: m.label,
      unit: m.unit === '°' ? 'deg' : 'mm',
      before: Number(m.value.toFixed(2)),
      after: Number(after[i].value.toFixed(2)),
    })),
  })

  const exportEdited = async () => {
    setBusy('glb')
    try {
      const buf = await viewerRef.current!.exportEditedGlb()
      downloadBlob(new Blob([buf], { type: 'model/gltf-binary' }), 'burun-duzenlenmis.glb')
    } catch {
      toast.error('Düzenlenmiş model dışa aktarılamadı.')
    } finally {
      setBusy(null)
    }
  }

  const exportSheet = () => {
    setBusy('sheet')
    requestAnimationFrame(() => {
      try {
        download(buildSheet(viewerRef.current!, values, before, after), 'burun-6-gorunum.png')
      } catch {
        toast.error('Görünüm paftası oluşturulamadı.')
      } finally {
        setBusy(null)
      }
    })
  }

  const onCurtainDown = (e: React.PointerEvent) => {
    e.preventDefault()
    e.stopPropagation()
    const el = stageRef.current!
    const move = (ev: PointerEvent) => {
      const r = el.getBoundingClientRect()
      setSplit(Math.min(0.97, Math.max(0.03, (ev.clientX - r.left) / r.width)))
    }
    const up = () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
  }

  const warnings = job.warnings ?? []

  return (
    <div className="flex flex-1 flex-col lg:min-h-0 lg:flex-row">
      <div ref={stageRef} className="viewer-bg sticky top-0 z-10 h-[48vh] shrink-0 overflow-hidden lg:relative lg:z-auto lg:h-auto lg:flex-1">
        <div ref={containerRef} className="absolute inset-0" />

        {(loading || loadError) && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-sm text-muted-foreground">
            {loadError ? (
              <>
                <AlertTriangle className="size-6 text-destructive" />
                {loadError}
              </>
            ) : (
              <>
                <Loader2 className="size-6 animate-spin text-primary" /> Model yükleniyor…
              </>
            )}
          </div>
        )}

        <div className="pointer-events-none absolute inset-x-0 top-0 flex flex-wrap items-start justify-between gap-2 p-3">
          <ToggleGroup
            value={[mode]}
            onValueChange={(v) => v[0] && setMode(v[0] as CompareMode)}
            variant="outline"
            size="sm"
            spacing={0}
            className="pointer-events-auto bg-background/70 backdrop-blur"
          >
            <ToggleGroupItem value="edit" aria-label="Düzenleme görünümü">
              <PencilRuler /> <span className="hidden sm:inline">Düzenle</span>
            </ToggleGroupItem>
            <ToggleGroupItem value="side" aria-label="Yan yana karşılaştır">
              <Columns2 /> <span className="hidden sm:inline">Yan yana</span>
            </ToggleGroupItem>
            <ToggleGroupItem value="curtain" aria-label="Perde ile karşılaştır">
              <SplitSquareHorizontal /> <span className="hidden sm:inline">Perde</span>
            </ToggleGroupItem>
          </ToggleGroup>

          <div className="pointer-events-auto flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              variant={zoom === 'nose' ? 'default' : 'outline'}
              className={cn(zoom !== 'nose' && 'bg-background/70 backdrop-blur')}
              onClick={() => goTo(view, zoom === 'nose' ? 'face' : 'nose')}
            >
              {zoom === 'nose' ? <ScanFace /> : <ZoomIn />}
              {zoom === 'nose' ? 'Tüm yüz' : 'Burna yakınlaş'}
            </Button>
          </div>
        </div>

        {mode === 'side' && (
          <>
            <div className="pointer-events-none absolute inset-y-0 left-1/2 w-px bg-white/15" />
            <span className="pointer-events-none absolute top-14 left-3 rounded-md bg-background/70 px-2 py-1 text-xs backdrop-blur">Önce</span>
            <span className="pointer-events-none absolute top-14 left-[calc(50%+0.75rem)] rounded-md bg-primary/90 px-2 py-1 text-xs text-primary-foreground">
              Sonra
            </span>
          </>
        )}

        {mode === 'curtain' && (
          <>
            <span className="pointer-events-none absolute top-14 left-3 rounded-md bg-background/70 px-2 py-1 text-xs backdrop-blur">Önce</span>
            <span className="pointer-events-none absolute top-14 right-3 rounded-md bg-primary/90 px-2 py-1 text-xs text-primary-foreground">Sonra</span>
            <div className="absolute inset-y-0 w-0" style={{ left: `${split * 100}%` }}>
              <div className="pointer-events-none absolute inset-y-0 -left-px w-0.5 bg-white/80 shadow-[0_0_12px_rgba(0,0,0,0.6)]" />
              <button
                type="button"
                aria-label="Perdeyi sürükleyin"
                onPointerDown={onCurtainDown}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft') setSplit((s) => Math.max(0.03, s - 0.03))
                  if (e.key === 'ArrowRight') setSplit((s) => Math.min(0.97, s + 0.03))
                }}
                className="absolute top-1/2 -left-5 flex size-10 -translate-y-1/2 cursor-ew-resize touch-none items-center justify-center rounded-full border-2 border-white bg-background/80 text-xs font-semibold shadow-lg backdrop-blur"
              >
                ⟷
              </button>
            </div>
          </>
        )}

        {heatmap && (
          <div className="pointer-events-none absolute bottom-20 left-3 flex flex-col gap-1 rounded-lg bg-background/75 p-2 text-[11px] backdrop-blur">
            <span className="font-medium">Değişim (mm)</span>
            <div className="h-2 w-40 rounded-full bg-[linear-gradient(90deg,#c7c7cc,#99b8f2,#3373ff,#ffd933,#f2261a)]" />
            <div className="flex justify-between text-muted-foreground">
              <span>0</span>
              <span>1</span>
              <span>2</span>
              <span>3+</span>
            </div>
          </div>
        )}

        <div className="absolute inset-x-0 bottom-0 flex justify-center p-3">
          <div className="flex max-w-full gap-1 overflow-x-auto rounded-xl border bg-background/75 p-1 backdrop-blur">
            {VIEWS.map((v, i) => (
              <Button
                key={v.id}
                size="sm"
                variant={view === v.id ? 'default' : 'ghost'}
                onClick={() => goTo(v.id, zoom)}
                title={`${v.label} (${i + 1})`}
              >
                {v.label}
              </Button>
            ))}
          </div>
        </div>
      </div>

      <aside className="flex w-full flex-col border-t lg:min-h-0 lg:w-[400px] lg:border-t-0 lg:border-l">
        <div className="flex flex-col gap-3 border-b p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-col">
              <span className="text-xs text-muted-foreground">Model hazırlanma süresi</span>
              <span className="font-mono text-lg font-semibold tabular-nums">{formatSeconds(generated)}</span>
            </div>
            {tier && <Badge className="bg-primary/15 text-primary">{tier}</Badge>}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" variant="outline" onClick={undo} disabled={!history.past.length} title="Geri al (Ctrl+Z)">
              <Undo2 /> Geri al
            </Button>
            <Button size="sm" variant="outline" onClick={redo} disabled={!history.future.length} title="Yinele (Ctrl+Y)">
              <Redo2 />
            </Button>
            <Button size="sm" variant="outline" onClick={reset} disabled={!changes.length}>
              <RotateCcw /> Sıfırla
            </Button>
            <DropdownMenu>
              <DropdownMenuTrigger render={<Button size="sm" className="ml-auto" />}>
                {busy ? <Loader2 className="animate-spin" /> : <Download />} Dışa aktar
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="w-64">
                <DropdownMenuGroup>
                  <DropdownMenuLabel>Orijinal model (düzenlenmemiş)</DropdownMenuLabel>
                  <DropdownMenuItem onClick={() => download(jobFile(job.id, 'model.glb'), 'burun-orijinal.glb')}>
                    <Download /> GLB (dokulu)
                  </DropdownMenuItem>
                  <DropdownMenuItem onClick={() => download(jobFile(job.id, 'model_obj.zip'), 'burun-orijinal-obj.zip')}>
                    <Download /> OBJ + doku (ZIP)
                  </DropdownMenuItem>
                </DropdownMenuGroup>
                <DropdownMenuSeparator />
                <DropdownMenuGroup>
                  <DropdownMenuLabel>Düzenleme</DropdownMenuLabel>
                  <DropdownMenuItem
                    onClick={() =>
                      downloadBlob(new Blob([JSON.stringify(changesJson(), null, 2)], { type: 'application/json' }), 'burun-degisiklikler.json')
                    }
                  >
                    <FileJson /> Değişiklikler (JSON)
                  </DropdownMenuItem>
                  <DropdownMenuItem onClick={exportEdited}>
                    <Download /> Düzenlenmiş model (GLB)
                  </DropdownMenuItem>
                  <DropdownMenuItem onClick={exportSheet}>
                    <ImageDown /> 6 görünüm paftası (PNG)
                  </DropdownMenuItem>
                </DropdownMenuGroup>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
          {warnings.length > 0 && (
            <div className="flex flex-col gap-1 rounded-lg border border-amber-400/30 bg-amber-400/5 p-2.5 text-xs">
              {warnings.map((w, i) => (
                <p key={i} className="flex gap-1.5 text-amber-200/90">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
                  {w.message_tr}
                </p>
              ))}
            </div>
          )}
        </div>

        <Tabs defaultValue="tools" className="flex flex-1 flex-col gap-0 lg:min-h-0">
          <TabsList className="mx-4 mt-3 grid w-auto grid-cols-2">
            <TabsTrigger value="tools">Burun araçları</TabsTrigger>
            <TabsTrigger value="measure">Ölçümler</TabsTrigger>
          </TabsList>
          <TabsContent value="tools" className="flex-1 px-2 pt-2 pb-6 lg:min-h-0 lg:overflow-y-auto">
            <p className="px-2 pb-2 text-xs text-muted-foreground">
              Bir araca dokunduğunuzda kamera o aracın en iyi görüldüğü açıya geçer. Değerler gerçek milimetre ve derecedir.
            </p>
            <h3 className="px-2 pt-1 pb-1 text-xs font-medium tracking-wide text-muted-foreground uppercase">Temel araçlar</h3>
            {TOOLS.filter((t) => t.basic).map((t) => (
              <ToolSlider
                key={t.id}
                tool={t}
                value={values[t.id]}
                active={activeTool === t.id}
                onFocus={() => focusTool(t.id)}
                onChange={(v) => setValues((s) => ({ ...s, [t.id]: v }))}
                onCommit={(v) => commitTool(t.id, v)}
              />
            ))}
            <h3 className="px-2 pt-4 pb-1 text-xs font-medium tracking-wide text-muted-foreground uppercase">Ek araçlar</h3>
            {TOOLS.filter((t) => !t.basic).map((t) => (
              <ToolSlider
                key={t.id}
                tool={t}
                value={values[t.id]}
                active={activeTool === t.id}
                onFocus={() => focusTool(t.id)}
                onChange={(v) => setValues((s) => ({ ...s, [t.id]: v }))}
                onCommit={(v) => commitTool(t.id, v)}
              />
            ))}
          </TabsContent>
          <TabsContent value="measure" className="flex-1 px-4 pt-3 pb-6 lg:min-h-0 lg:overflow-y-auto">
            <div className="flex flex-col gap-3">
              <label className="flex items-center justify-between gap-3 rounded-lg border p-3 text-sm">
                <span className="flex items-center gap-2">
                  <Ruler className="size-4 text-primary" /> Ölçüm çizgilerini göster
                </span>
                <Switch checked={showLines} onCheckedChange={setShowLines} />
              </label>
              <label className="flex items-center justify-between gap-3 rounded-lg border p-3 text-sm">
                <span className="flex items-center gap-2">
                  <Flame className="size-4 text-primary" /> Değişim haritası (mm)
                </span>
                <Switch checked={heatmap} onCheckedChange={setHeatmap} />
              </label>
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-xs text-muted-foreground">
                    <th className="py-2 font-normal">Ölçüm</th>
                    <th className="py-2 text-right font-normal">Önce</th>
                    <th className="py-2 text-right font-normal">Sonra</th>
                    <th className="py-2 text-right font-normal">Fark</th>
                  </tr>
                </thead>
                <tbody>
                  {before.map((m, i) => {
                    const d = after[i].value - m.value
                    const f = (x: number) => x.toFixed(1).replace('.', ',')
                    return (
                      <tr key={m.id} className="border-t">
                        <td className="py-2 pr-2">{m.label}</td>
                        <td className="py-2 text-right font-mono tabular-nums">
                          {f(m.value)}
                          {m.unit === '°' ? '°' : ''}
                        </td>
                        <td className="py-2 text-right font-mono tabular-nums">
                          {f(after[i].value)}
                          {m.unit === '°' ? '°' : ''}
                        </td>
                        <td className={cn('py-2 text-right font-mono tabular-nums', Math.abs(d) >= 0.05 ? 'text-primary' : 'text-muted-foreground')}>
                          {Math.abs(d) < 0.05 ? '–' : `${d > 0 ? '+' : '−'}${f(Math.abs(d))}`}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              <p className="text-xs text-muted-foreground">
                Uzunluklar milimetre, açılar derecedir. Model ölçeği iris çapından (≈11,7 mm) hesaplanır.
              </p>
              {changes.length > 0 && (
                <div className="flex flex-col gap-1 rounded-lg bg-muted/40 p-3 text-xs">
                  <span className="font-medium">Uygulanan değişiklikler</span>
                  {changes.map((t) => (
                    <span key={t.id} className="flex justify-between text-muted-foreground">
                      {t.label} <span className="font-mono text-foreground">{formatValue(values[t.id], t.unit)}</span>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </TabsContent>
        </Tabs>

        <div className="flex gap-2 border-t p-3">
          <Button variant="outline" size="sm" className="flex-1" onClick={onNew}>
            <Upload /> Yeni fotoğraflar
          </Button>
          <Button variant="destructive" size="sm" className="flex-1" onClick={onDelete}>
            <Trash2 /> Verilerimi sil
          </Button>
        </div>
      </aside>
    </div>
  )
}
