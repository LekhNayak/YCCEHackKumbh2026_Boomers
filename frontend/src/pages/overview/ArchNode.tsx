export interface ArchNodeProps {
  id: string
  title: string
  sub?: string
  chip?: string
  muted?: boolean
  lit: boolean
  pinned: boolean
  nodes: Map<string, HTMLElement>
  onHover: (id: string | null) => void
  onPick: (id: string) => void
}

/** A diagram node. Registers its element so the diagram can measure connector end points. */
export function ArchNode({ id, title, sub, chip, muted, lit, pinned, nodes, onHover, onPick }: ArchNodeProps) {
  const cls = ['arch-node', lit && 'is-active', muted && 'is-muted', pinned && 'is-pinned'].filter(Boolean).join(' ')
  return (
    <button
      type="button"
      className={cls}
      ref={el => { if (el) nodes.set(id, el); else nodes.delete(id) }}
      onMouseEnter={() => onHover(id)}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover(id)}
      onBlur={() => onHover(null)}
      onClick={() => onPick(id)}
    >
      <span className="arch-node-title">{title}{chip && <span className="chip arch-node-chip">{chip}</span>}</span>
      {sub && <span className="arch-node-sub">{sub}</span>}
    </button>
  )
}
