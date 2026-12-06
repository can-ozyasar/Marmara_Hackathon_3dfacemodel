import { Slider as SliderPrimitive } from '@base-ui/react/slider'
import { RotateCcw } from 'lucide-react'
import { formatValue, type ToolDef } from '@/lib/nose/tools'
import { cn } from '@/lib/utils'

export function ToolSlider({
  tool,
  value,
  active,
  onFocus,
  onChange,
  onCommit,
}: {
  tool: ToolDef
  value: number
  active: boolean
  onFocus: () => void
  onChange: (v: number) => void
  onCommit: (v: number) => void
}) {
  const span = tool.max - tool.min
  const zero = ((0 - tool.min) / span) * 100
  const pos = ((value - tool.min) / span) * 100
  const left = Math.min(zero, pos)
  const width = Math.abs(pos - zero)
  const changed = value !== 0

  return (
    <div
      className={cn(
        'flex flex-col gap-2 rounded-lg border p-3 transition-colors',
        active ? 'border-primary/60 bg-primary/5' : 'border-transparent hover:bg-muted/40',
      )}
      onPointerDown={onFocus}
      onFocusCapture={onFocus}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="text-sm font-medium" title={tool.hint}>
          {tool.label}
        </span>
        <div className="flex items-center gap-1">
          <span
            className={cn(
              'rounded-md px-1.5 py-0.5 font-mono text-xs tabular-nums',
              changed ? 'bg-primary/15 text-primary' : 'text-muted-foreground',
            )}
          >
            {formatValue(value, tool.unit)}
          </span>
          <button
            type="button"
            className={cn('rounded p-1 text-muted-foreground hover:text-foreground', !changed && 'invisible')}
            onClick={() => onCommit(0)}
            aria-label={`${tool.label} sıfırla`}
          >
            <RotateCcw className="size-3" />
          </button>
        </div>
      </div>
      <SliderPrimitive.Root
        value={value}
        min={tool.min}
        max={tool.max}
        step={tool.step}
        thumbAlignment="edge"
        onValueChange={(v) => onChange(Array.isArray(v) ? v[0] : v)}
        onValueCommitted={(v) => onCommit(Array.isArray(v) ? v[0] : v)}
      >
        <SliderPrimitive.Control className="relative flex h-5 w-full touch-none items-center select-none">
          <SliderPrimitive.Track className="relative h-1.5 w-full rounded-full bg-muted">
            {tool.min < 0 && <span className="absolute top-1/2 h-3 w-px -translate-y-1/2 bg-muted-foreground/60" style={{ left: `${zero}%` }} />}
            <span className="absolute inset-y-0 rounded-full bg-primary" style={{ left: `${left}%`, width: `${width}%` }} />
          </SliderPrimitive.Track>
          <SliderPrimitive.Thumb
            aria-label={tool.label}
            getAriaValueText={(_, v) => formatValue(v, tool.unit)}
            className="block size-4 rounded-full border-2 border-primary bg-background shadow ring-primary/30 outline-none hover:ring-4 focus-visible:ring-4" />
        </SliderPrimitive.Control>
      </SliderPrimitive.Root>
      <div className="flex justify-between text-[11px] text-muted-foreground">
        <span>
          {tool.negLabel} ({formatValue(tool.min, tool.unit).replace(' ', '\u00a0')})
        </span>
        <span>
          {tool.posLabel} ({formatValue(tool.max, tool.unit).replace(' ', '\u00a0')})
        </span>
      </div>
    </div>
  )
}
