import type { NoseViewer } from './viewer'
import { VIEWS } from './nose/views'
import { TOOLS, formatValue, type ToolValues } from './nose/tools'
import type { Measurement } from './nose/deform'

/** Builds the 6-view before/after sheet as a PNG data URL. */
export function buildSheet(
  viewer: NoseViewer,
  values: ToolValues,
  before: Measurement[],
  after: Measurement[],
): string {
  const tile = 340
  const pad = 28
  const labelW = 90
  const headerH = 92
  const footerH = 190
  const W = labelW + VIEWS.length * tile + pad * 2
  const H = headerH + 2 * tile + 34 + footerH + pad
  const canvas = document.createElement('canvas')
  canvas.width = W
  canvas.height = H
  const ctx = canvas.getContext('2d')!
  ctx.fillStyle = '#0b0f17'
  ctx.fillRect(0, 0, W, H)

  ctx.fillStyle = '#e6edf3'
  ctx.font = '600 30px system-ui, sans-serif'
  ctx.fillText('Burun simülasyonu · 6 standart görünüm', pad, 46)
  ctx.font = '16px system-ui, sans-serif'
  ctx.fillStyle = '#8b949e'
  ctx.fillText(new Date().toLocaleString('tr-TR'), pad, 74)

  VIEWS.forEach((v, i) => {
    const x = pad + labelW + i * tile
    ctx.fillStyle = '#c9d1d9'
    ctx.font = '600 18px system-ui, sans-serif'
    ctx.textAlign = 'center'
    ctx.fillText(v.label, x + tile / 2, headerH + 18)
    ctx.textAlign = 'left'
    ;(['before', 'after'] as const).forEach((which, row) => {
      const img = viewer.renderView(v.id, which, tile, 'face')
      ctx.drawImage(img, x + 2, headerH + 30 + row * tile, tile - 4, tile - 4)
    })
  })
  ctx.font = '600 20px system-ui, sans-serif'
  ctx.fillStyle = '#c9d1d9'
  ctx.fillText('Önce', pad, headerH + 30 + tile / 2)
  ctx.fillStyle = '#5eead4'
  ctx.fillText('Sonra', pad, headerH + 30 + tile + tile / 2)

  const fy = headerH + 30 + 2 * tile + 34
  ctx.fillStyle = '#e6edf3'
  ctx.font = '600 18px system-ui, sans-serif'
  ctx.fillText('Uygulanan değişiklikler', pad, fy)
  ctx.font = '16px system-ui, sans-serif'
  const changes = TOOLS.filter((t) => values[t.id] !== 0)
  ctx.fillStyle = '#c9d1d9'
  if (changes.length === 0) ctx.fillText('Değişiklik yok', pad, fy + 28)
  changes.forEach((t, i) => {
    const col = Math.floor(i / 4)
    const row = i % 4
    ctx.fillText(`${t.label}: ${formatValue(values[t.id], t.unit)}`, pad + col * 330, fy + 28 + row * 26)
  })

  const mx = W - pad - 960
  ctx.fillStyle = '#e6edf3'
  ctx.font = '600 18px system-ui, sans-serif'
  ctx.fillText('Ölçümler (önce → sonra)', mx, fy)
  ctx.font = '16px system-ui, sans-serif'
  before.forEach((m, i) => {
    const a = after[i]
    const col = Math.floor(i / 3)
    const row = i % 3
    const f = (x: number) => `${x.toFixed(1).replace('.', ',')}${m.unit === '°' ? '°' : ' mm'}`
    ctx.fillStyle = '#c9d1d9'
    ctx.fillText(`${m.label}: ${f(m.value)} → ${f(a.value)}`, mx + col * 480, fy + 28 + row * 26)
  })
  return canvas.toDataURL('image/png')
}
