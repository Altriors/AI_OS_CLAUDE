// Main environment visualisation. Priority: backend frame > state-based renderer > honest placeholder.
export default function EnvView({ env, obs, frame, lost }: { env: string; obs?: number[]; frame?: string; lost?: boolean }) {
  let body;
  if (frame) {
    const src = frame.startsWith('data:') ? frame : `data:image/jpeg;base64,${frame}`;
    body = <img src={src} alt="Environment frame from backend" className="max-h-full max-w-full object-contain" />;
  } else if (obs && env === 'CartPole-v1' && obs.length >= 4) {
    const x = Math.max(-2.4, Math.min(2.4, obs[0])), th = obs[2];
    const cx = 200 + (x / 2.4) * 140;
    body = (
      <svg viewBox="0 0 400 200" className="w-full h-full" role="img" aria-label="State-based CartPole rendering">
        <line x1="40" y1="150" x2="360" y2="150" stroke="#94a3b8" strokeWidth="2" />
        <rect x={cx - 25} y="135" width="50" height="22" fill="#334155" rx="3" />
        <line x1={cx} y1="135" x2={cx + Math.sin(th) * 90} y2={135 - Math.cos(th) * 90} stroke="#c2410c" strokeWidth="6" strokeLinecap="round" />
        <circle cx={cx} cy="135" r="4" fill="#0f172a" />
      </svg>
    );
  } else if (obs && env === 'MountainCar-v0' && obs.length >= 2) {
    const y = (p: number) => 150 - (Math.sin(3 * p) * 0.45 + 0.55) * 100;
    const px = (p: number) => 200 + (p / 0.9) * 170;
    const pts = Array.from({ length: 60 }, (_, i) => { const p = -1.2 + (i / 59) * 1.8; return `${px(p)},${y(p)}`; }).join(' ');
    body = (
      <svg viewBox="0 0 400 200" className="w-full h-full" role="img" aria-label="State-based MountainCar rendering">
        <polyline points={pts} fill="none" stroke="#64748b" strokeWidth="2" />
        <circle cx={px(obs[0])} cy={y(obs[0]) - 8} r="8" fill="#334155" />
      </svg>
    );
  } else if (obs) {
    body = <div className="muted text-center p-4">No frames from backend and no state-based renderer for <b>{env}</b>. Observation values are shown in the panel on the right.</div>;
  } else {
    body = <div className="muted text-center p-4">No rendering data yet. Create a session and press Play or Step. <br />(Placeholder — nothing is being rendered.)</div>;
  }
  return (
    <div className="relative bg-slate-50 border border-slate-200 rounded-lg h-64 flex items-center justify-center overflow-hidden">
      {body}
      {lost && <div className="absolute top-2 left-2 right-2 bg-red-600 text-white text-xs rounded px-2 py-1 text-center" role="alert">Stream lost — showing last valid frame. Reconnecting…</div>}
    </div>
  );
}
