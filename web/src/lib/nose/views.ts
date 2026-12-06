export type ViewName = 'front' | 'right45' | 'left45' | 'right90' | 'left90' | 'below'

export interface ViewDef {
  id: ViewName
  label: string
  short: string
  dir: [number, number, number]
}

// "Right" is the subject's own right, which lies on the model's -x side.
export const VIEWS: ViewDef[] = [
  { id: 'front', label: 'Ön', short: 'Ön', dir: [0, 0, 1] },
  { id: 'right45', label: 'Sağ 45°', short: 'Sağ 45', dir: [-Math.SQRT1_2, 0, Math.SQRT1_2] },
  { id: 'left45', label: 'Sol 45°', short: 'Sol 45', dir: [Math.SQRT1_2, 0, Math.SQRT1_2] },
  { id: 'right90', label: 'Sağ profil', short: 'Sağ 90', dir: [-1, 0, 0] },
  { id: 'left90', label: 'Sol profil', short: 'Sol 90', dir: [1, 0, 0] },
  { id: 'below', label: 'Alttan', short: 'Alt', dir: [0, -0.85, 0.53] },
]

export const VIEW_BY_ID = Object.fromEntries(VIEWS.map((v) => [v.id, v])) as Record<ViewName, ViewDef>
