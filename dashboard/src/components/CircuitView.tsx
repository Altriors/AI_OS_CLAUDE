import type { CircuitDesc } from '../api/types';
type G = CircuitDesc['layers'][0]['gates'][0];
/** Draws exactly the gates of the backend description. `run` restarts the sweep after each forward pass. */
export function CircuitDiagram({ c, angles, z, run = 0 }: { c: CircuitDesc; angles?: number[]; z?: number[]; run?: number }) {
  const W = 78, H = 62, y = (q: number) => 44 + q * H;
  let x = 48;
  const gates: { g: G; x: number; enc: boolean }[] = [], bands: { n: string; x: number; w: number; enc: boolean }[] = [];
  c.layers.forEach((l) => {
    const enc = /encod|embed/i.test(l.name), used: Set<number>[] = [];
    l.gates.forEach((g) => {
      const q = [...g.targets, ...(g.controls ?? [])], lo = Math.min(...q), hi = Math.max(...q);
      // keep the backend's gate order: place after the last column that touches these wires
      let col = 0;
      used.forEach((s, i) => { for (let k = lo; k <= hi; k++) if (s.has(k)) col = Math.max(col, i + 1); });
      used[col] ||= new Set();
      for (let k = lo; k <= hi; k++) used[col].add(k);
      gates.push({ g, x: x + col * W + W / 2, enc });
    });
    const w = Math.max(1, used.length) * W;
    bands.push({ n: l.name, x, w, enc }); x += w + 12;
  });
  const width = x + 90, height = y(c.nQubits - 1) + 40;
  return (
    <div className="overflow-x-auto rounded-lg p-2" style={{ background: '#050914' }}>
      <svg width={width} height={height} role="img" aria-label="Quantum circuit drawn from the backend description" fontFamily="monospace">
        {bands.map((b, i) => <g key={i}><rect x={b.x} y={4} width={b.w} height={height - 8} rx={8} fill={b.enc ? '#0f766e' : '#6d28d9'} opacity={i % 2 ? 0.26 : 0.16} /><text x={b.x + 6} y={17} fontSize={11} fill="#e2e8f0">{b.n}</text></g>)}
        {Array.from({ length: c.nQubits }, (_, q) => <g key={q}><text x={6} y={y(q) + 4} fontSize={13} fill="#f8fafc">q{q}</text><line x1={34} x2={width - 66} y1={y(q)} y2={y(q)} stroke="#cbd5e1" strokeWidth={2} /></g>)}
        {gates.map(({ g, x: gx, enc }, i) => {
          const ctl = g.controls ?? [], all = [...g.targets, ...ctl], name = g.name.toUpperCase();
          const kind = ctl.length ? 'entangle' : enc ? 'encoding' : 'rotation';
          return (
            <g key={`${run}-${i}`} data-gate-kind={kind}>

              {ctl.length > 0 && <line x1={gx} x2={gx} y1={y(Math.min(...all))} y2={y(Math.max(...all))} stroke="#fbbf24" strokeWidth={3} />}
              {ctl.map((q) => <circle key={q} cx={gx} cy={y(q)} r={7} fill="#fbbf24" />)}
              {g.targets.map((q) => ctl.length && (name === 'CNOT' || name === 'CX')
                ? <g key={q} stroke="#fbbf24" strokeWidth={2.5}><circle cx={gx} cy={y(q)} r={13} fill="#050914" /><path d={`M${gx - 13} ${y(q)}h26M${gx} ${y(q) - 13}v26`} /></g>
                : <g key={q}><rect x={gx - 33} y={y(q) - 22} width={66} height={44} rx={7} fill={enc ? '#0d9488' : '#7c3aed'} stroke={enc ? '#5eead4' : '#c4b5fd'} strokeWidth={2} />
                  <text x={gx} y={y(q) - 5} textAnchor="middle" fontSize={13} fontWeight={700} fill="#fff">{g.name}</text>
                  <text x={gx} y={y(q) + 13} textAnchor="middle" fontSize={10} fill="#fff">{enc && angles?.[q] !== undefined ? `θ=${angles[q].toFixed(2)}` : g.param ?? ''}</text>
                  <title>{g.name} q{q} {g.param ?? ''} {g.value !== undefined ? String(g.value) : ''}</title></g>)}
            </g>
          );
        })}
        {(c.measuredQubits ?? []).map((q) => <g key={q}><rect x={width - 66} y={y(q) - 18} width={60} height={36} rx={7} fill="#facc15" /><text x={width - 36} y={y(q) - 3} textAnchor="middle" fontSize={12} fontWeight={700} fill="#111">⟨Z⟩</text><text x={width - 36} y={y(q) + 12} textAnchor="middle" fontSize={11} fill="#111">{z?.[q] !== undefined ? z[q].toFixed(3) : '—'}</text></g>)}
        {run > 0 && <rect key={run} x={34} y={4} width={5} height={height - 8} fill="#38bdf8" opacity={0}><animate ref={(a: any) => a?.beginElement?.()} attributeName="x" from={34} to={width - 6} dur="0.9s" begin="indefinite" /><animate ref={(a: any) => a?.beginElement?.()} attributeName="opacity" values="0;0.8;0" dur="0.9s" begin="indefinite" /></rect>}
      </svg>
      <div className="flex gap-4 text-xs mt-1 flex-wrap" style={{ color: '#e2e8f0' }}><span style={{ color: '#5eead4' }}>■ encoding</span><span style={{ color: '#c4b5fd' }}>■ trainable rotation</span><span style={{ color: '#fbbf24' }}>● entanglement</span><span style={{ color: '#facc15' }}>■ measurement</span></div>
    </div>
  );
}
