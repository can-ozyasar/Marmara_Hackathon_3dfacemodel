import { TOOLS, zeroValues, type ToolValues } from './nose/tools'

export interface History {
  past: ToolValues[]
  present: ToolValues
  future: ToolValues[]
}

export type HistoryAction = { type: 'commit'; values: ToolValues } | { type: 'undo' } | { type: 'redo' }

const LIMIT = 100

export const initialHistory = (): History => ({ past: [], present: zeroValues(), future: [] })

function same(a: ToolValues, b: ToolValues) {
  return TOOLS.every((t) => a[t.id] === b[t.id])
}

export function historyReducer(h: History, a: HistoryAction): History {
  switch (a.type) {
    case 'commit':
      if (same(h.present, a.values)) return h
      return { past: [...h.past, h.present].slice(-LIMIT), present: a.values, future: [] }
    case 'undo':
      if (!h.past.length) return h
      return { past: h.past.slice(0, -1), present: h.past[h.past.length - 1], future: [h.present, ...h.future] }
    case 'redo':
      if (!h.future.length) return h
      return { past: [...h.past, h.present], present: h.future[0], future: h.future.slice(1) }
  }
}
