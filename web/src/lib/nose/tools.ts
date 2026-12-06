import type { ViewName } from './views'

export type ToolId =
  | 'dorsum_hump'
  | 'tip_projection'
  | 'tip_rotation'
  | 'tip_width'
  | 'alar_base_width'
  | 'dorsum_width'
  | 'radix'
  | 'nose_length'
  | 'columella_show'
  | 'alar_flare'
  | 'deviation'
  | 'supratip'

export type ToolUnit = 'mm' | '°' | '%'

export interface ToolDef {
  id: ToolId
  label: string
  hint: string
  unit: ToolUnit
  min: number
  max: number
  step: number
  basic: boolean
  view: ViewName
  negLabel: string
  posLabel: string
}

export const TOOLS: ToolDef[] = [
  {
    id: 'dorsum_hump',
    label: 'Burun sırtı kemeri',
    hint: 'Burun sırtındaki kemeri (hörgücü) düşürür ya da belirginleştirir.',
    unit: 'mm',
    min: -4,
    max: 2,
    step: 0.1,
    basic: true,
    view: 'right90',
    negLabel: 'Düzleştir',
    posLabel: 'Belirginleştir',
  },
  {
    id: 'tip_projection',
    label: 'Burun ucu çıkıklığı',
    hint: 'Burun ucunu yüzden öne çıkarır ya da geriye alır.',
    unit: 'mm',
    min: -4,
    max: 4,
    step: 0.1,
    basic: true,
    view: 'right90',
    negLabel: 'Geri al',
    posLabel: 'Öne çıkar',
  },
  {
    id: 'tip_rotation',
    label: 'Burun ucu rotasyonu',
    hint: 'Burun ucunu yukarı kaldırır (kalkık) ya da aşağı indirir (düşük).',
    unit: '°',
    min: -15,
    max: 15,
    step: 0.5,
    basic: true,
    view: 'right90',
    negLabel: 'Aşağı',
    posLabel: 'Yukarı',
  },
  {
    id: 'tip_width',
    label: 'Burun ucu genişliği',
    hint: 'Burun ucunun iki yanındaki kubbeler arasındaki genişlik.',
    unit: 'mm',
    min: -3,
    max: 1,
    step: 0.1,
    basic: true,
    view: 'front',
    negLabel: 'İncelt',
    posLabel: 'Genişlet',
  },
  {
    id: 'alar_base_width',
    label: 'Kanat tabanı genişliği',
    hint: 'Burun kanatlarının yanağa birleştiği yerler arasındaki genişlik.',
    unit: 'mm',
    min: -4,
    max: 2,
    step: 0.1,
    basic: true,
    view: 'below',
    negLabel: 'Daralt',
    posLabel: 'Genişlet',
  },
  {
    id: 'dorsum_width',
    label: 'Burun sırtı genişliği',
    hint: 'Burun sırtının (kemik-kıkırdak bölümünün) önden görünen genişliği.',
    unit: 'mm',
    min: -2,
    max: 2,
    step: 0.1,
    basic: true,
    view: 'front',
    negLabel: 'İncelt',
    posLabel: 'Genişlet',
  },
  {
    id: 'radix',
    label: 'Burun kökü (radix)',
    hint: 'İki göz arasındaki burun kökünün yüksekliği.',
    unit: 'mm',
    min: -3,
    max: 3,
    step: 0.1,
    basic: false,
    view: 'right90',
    negLabel: 'Alçalt',
    posLabel: 'Yükselt',
  },
  {
    id: 'nose_length',
    label: 'Burun uzunluğu',
    hint: 'Burun kökünden burun ucuna olan uzunluk.',
    unit: 'mm',
    min: -5,
    max: 5,
    step: 0.1,
    basic: false,
    view: 'right90',
    negLabel: 'Kısalt',
    posLabel: 'Uzat',
  },
  {
    id: 'columella_show',
    label: 'Kolumella görünürlüğü',
    hint: 'Burun delikleri arasındaki köprünün yandan ne kadar göründüğü.',
    unit: 'mm',
    min: -3,
    max: 3,
    step: 0.1,
    basic: false,
    view: 'right90',
    negLabel: 'Gizle',
    posLabel: 'Göster',
  },
  {
    id: 'alar_flare',
    label: 'Kanat açıklığı',
    hint: 'Burun kanatlarının dışa doğru açıklığı (flare).',
    unit: 'mm',
    min: -2,
    max: 2,
    step: 0.1,
    basic: false,
    view: 'front',
    negLabel: 'Topla',
    posLabel: 'Aç',
  },
  {
    id: 'deviation',
    label: 'Eğrilik düzeltme',
    hint: 'Burnu yüzün orta hattına göre simetrik hale getirir.',
    unit: '%',
    min: 0,
    max: 100,
    step: 1,
    basic: false,
    view: 'front',
    negLabel: 'Olduğu gibi',
    posLabel: 'Tam düz',
  },
  {
    id: 'supratip',
    label: 'Supratip dolgunluğu',
    hint: 'Burun ucunun hemen üstündeki bölgenin dolgunluğu.',
    unit: 'mm',
    min: -2,
    max: 2,
    step: 0.1,
    basic: false,
    view: 'right90',
    negLabel: 'Kırılım ver',
    posLabel: 'Doldur',
  },
]

export const TOOL_BY_ID = Object.fromEntries(TOOLS.map((t) => [t.id, t])) as Record<ToolId, ToolDef>

export type ToolValues = Record<ToolId, number>

export function zeroValues(): ToolValues {
  return Object.fromEntries(TOOLS.map((t) => [t.id, 0])) as ToolValues
}

export function formatValue(value: number, unit: ToolUnit): string {
  const digits = unit === 'mm' ? 1 : 0
  const sign = value > 0 ? '+' : value < 0 ? '−' : ''
  const abs = Math.abs(value).toFixed(unit === '°' && value % 1 !== 0 ? 1 : digits)
  return `${sign}${abs.replace('.', ',')} ${unit}`
}
