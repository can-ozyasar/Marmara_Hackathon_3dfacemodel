import type { PhotoKind } from '@/lib/api'

const YAW: Record<PhotoKind, number> = { front: 0, right45: 45, left45: -45, right90: 90, left90: -90, bottom: 0 }

/** Small head drawing showing which way the face should point in the photo. */
export function PoseIcon({ kind, className }: { kind: PhotoKind; className?: string }) {
  if (kind === 'bottom') {
    return (
      <svg viewBox="0 0 80 80" className={className} aria-hidden>
        <ellipse cx={40} cy={42} rx={25} ry={24} className="fill-muted stroke-muted-foreground/50" strokeWidth={1.5} />
        <path
          d="M 24 52 L 40 20 L 56 52 Q 40 59 24 52 Z"
          className="fill-none stroke-primary"
          strokeWidth={2.4}
          strokeLinejoin="round"
        />
        <ellipse cx={34} cy={46} rx={3.6} ry={5.2} className="fill-foreground/70" />
        <ellipse cx={46} cy={46} rx={3.6} ry={5.2} className="fill-foreground/70" />
      </svg>
    )
  }
  const yaw = (YAW[kind] * Math.PI) / 180
  const s = Math.sin(yaw)
  const c = Math.cos(yaw)
  const cx = 40
  const eye = (side: -1 | 1) => cx + 13 * Math.sin(yaw + side * 0.55)
  const eyeVisible = (side: -1 | 1) => Math.cos(yaw + side * 0.55) > 0.05
  const noseX = cx + 25 * s
  return (
    <svg viewBox="0 0 80 80" className={className} aria-hidden>
      <ellipse cx={cx} cy={40} rx={24} ry={29} className="fill-muted stroke-muted-foreground/50" strokeWidth={1.5} />
      {Math.abs(s) > 0.3 && (
        <ellipse cx={cx - 14 * Math.sign(s) * Math.abs(s)} cy={42} rx={3.5} ry={6} className="fill-muted-foreground/30" />
      )}
      {([-1, 1] as const).map((side) =>
        eyeVisible(side) ? (
          <ellipse key={side} cx={eye(side)} cy={36} rx={3.6 * Math.max(0.35, Math.cos(yaw + side * 0.55))} ry={2.2} className="fill-foreground/70" />
        ) : null,
      )}
      <path
        d={`M ${cx + 22 * s} 38 L ${noseX + 4 * Math.sign(s)} 50 L ${cx + 20 * s} 52`}
        className="fill-none stroke-primary"
        strokeWidth={2.4}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path d={`M ${cx + 17 * s - 6 * c} 60 Q ${cx + 17 * s} ${62} ${cx + 17 * s + 6 * c} 60`} className="fill-none stroke-foreground/50" strokeWidth={1.6} strokeLinecap="round" />
    </svg>
  )
}
