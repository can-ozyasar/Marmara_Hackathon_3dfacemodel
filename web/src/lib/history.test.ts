import { describe, expect, it } from 'vitest'
import { historyReducer, initialHistory } from './history'
import { zeroValues } from './nose/tools'

describe('undo / redo history', () => {
  it('undoes and redoes commits in order, and a new commit clears redo', () => {
    let h = initialHistory()
    const a = { ...zeroValues(), dorsum_hump: -2 }
    const b = { ...a, tip_rotation: 10 }
    h = historyReducer(h, { type: 'commit', values: a })
    h = historyReducer(h, { type: 'commit', values: b })
    h = historyReducer(h, { type: 'undo' })
    expect(h.present).toEqual(a)
    h = historyReducer(h, { type: 'redo' })
    expect(h.present).toEqual(b)
    h = historyReducer(h, { type: 'undo' })
    h = historyReducer(h, { type: 'commit', values: { ...a, tip_width: -1 } })
    expect(h.future).toHaveLength(0)
    h = historyReducer(h, { type: 'commit', values: zeroValues() })
    h = historyReducer(h, { type: 'undo' })
    expect(h.present.tip_width).toBe(-1)
  })

  it('ignores commits that change nothing', () => {
    const h = initialHistory()
    expect(historyReducer(h, { type: 'commit', values: zeroValues() })).toBe(h)
  })
})
