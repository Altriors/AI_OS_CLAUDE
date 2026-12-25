// Environment-specific drawing of ONE observation. Each environment has its own drawing and vocabulary; nothing here is shared between
// environments, and all values come from the RAW environment observation (physical values), not from the scaled network input.
import type { ObservationInfo } from '../api/types';

export type EnvSlug = 'cartpole' | 'lunarlander' | 'maze_v2' | 'mountaincar';
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const W = 420, H = 190;

function Frame({ label, children }: { label: string; children: React.ReactNode }) {
  return <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-full max-h-56 bg-slate-50 border border-slate-200 rounded-lg" role="img" aria-label={label}>{children}</svg>;
}

function CartPoleDrawing({ o }: { o: number[] }) {
  const x = clamp(o[0], -2.4, 2.4), th = o[2];
  const cx = W / 2 + (x / 2.4) * 150, y0 = 135;
  const lim = 0.2095; // CartPole terminates beyond about 12 degrees
  return (
    <Frame label="CartPole state: cart position and pole angle">
      <line x1={W / 2 - 150} x2={W / 2 + 150} y1={y0 + 14} y2={y0 + 14} stroke="#94a3b8" strokeWidth={2} />
      {[-2.4, 0, 2.4].map((t) => <g key={t}><line x1={W / 2 + (t / 2.4) * 150} x2={W / 2 + (t / 2.4) * 150} y1={y0 + 14} y2={y0 + 20} stroke="#94a3b8" /><text x={W / 2 + (t / 2.4) * 150} y={y0 + 32} fontSize={10} textAnchor="middle" fill="#64748b">{t}</text></g>)}
      <rect x={cx - 26} y={y0 - 8} width={52} height={22} rx={3} fill="#334155" />
      {[-lim, lim].map((a) => <line key={a} x1={cx} y1={y0 - 8} x2={cx + Math.sin(a) * 70} y2={y0 - 8 - Math.cos(a) * 70} stroke="#cbd5e1" strokeDasharray="3 3" />)}
      <line x1={cx} y1={y0 - 8} x2={cx + Math.sin(th) * 80} y2={y0 - 8 - Math.cos(th) * 80} stroke="#c2410c" strokeWidth={6} strokeLinecap="round" />
      <circle cx={cx} cy={y0 - 8} r={4} fill="#0f172a" />
      <text x={8} y={16} fontSize={11} fill="#334155">cart {o[0].toFixed(3)} m · pole {(th * 180 / Math.PI).toFixed(2)}° · dashed = termination limit (±12°)</text>
    </Frame>
  );
}

function LunarLanderDrawing({ o }: { o: number[] }) {
  const sx = (x: number) => W / 2 + clamp(x, -1.5, 1.5) * 120;
  const sy = (y: number) => 160 - clamp(y, 0, 1.6) * 90;
  const [x, y, vx, vy, ang, , left, right] = o;
  const px = sx(x), py = sy(y);
  const deg = (ang * 180) / Math.PI;
  return (
    <Frame label="LunarLander state: lander position, angle, velocity and leg contacts">
      <line x1={20} x2={W - 20} y1={160} y2={160} stroke="#94a3b8" strokeWidth={2} />
      <rect x={sx(-0.2)} y={158} width={sx(0.2) - sx(-0.2)} height={4} fill="#16a34a" />
      <line x1={sx(-0.2)} x2={sx(-0.2)} y1={158} y2={140} stroke="#16a34a" /><line x1={sx(0.2)} x2={sx(0.2)} y1={158} y2={140} stroke="#16a34a" />
      <text x={sx(0)} y={178} fontSize={10} textAnchor="middle" fill="#16a34a">landing pad</text>
      <g transform={`translate(${px} ${py}) rotate(${deg})`}>
        <polygon points="-10,-9 10,-9 14,6 -14,6" fill="#334155" />
        <line x1={-12} y1={6} x2={-18} y2={16} stroke={left ? '#dc2626' : '#94a3b8'} strokeWidth={3} strokeLinecap="round" />
        <line x1={12} y1={6} x2={18} y2={16} stroke={right ? '#dc2626' : '#94a3b8'} strokeWidth={3} strokeLinecap="round" />
      </g>
      <line x1={px} y1={py} x2={px + clamp(vx, -5, 5) * 14} y2={py - clamp(vy, -5, 5) * 14} stroke="#4f46e5" strokeWidth={2} />
      <text x={8} y={16} fontSize={11} fill="#334155">position ({x.toFixed(2)}, {y.toFixed(2)}) · angle {deg.toFixed(1)}° · legs: left {left ? 'on ground' : 'off'}, right {right ? 'on ground' : 'off'} · blue line = velocity</text>
    </Frame>
  );
}

function MazeDrawing({ o, info }: { o: number[]; info?: ObservationInfo }) {
  const m = info?.maze;
  if (!m) return <div className="muted p-4 bg-slate-50 border border-slate-200 rounded-lg">The maze layout is not available from the backend for this model, so the grid cannot be drawn. The labelled values are shown in the table.</div>;
  const cell = Math.min(160 / m.rows, 360 / m.cols), ox = 10, oy = 22;
  const walls = new Set(m.walls.map(([r, c]) => `${r},${c}`));
  const r = Math.round(o[0] * (m.rows - 1)), c = Math.round(o[1] * (m.cols - 1));
  const gr = Math.round(r + o[2] * (m.rows - 1)), gc = Math.round(c + o[3] * (m.cols - 1));
  const blocked = [o[4], o[5], o[6], o[7]]; // up, down, left, right
  const inGrid = (a: number, b: number) => a >= 0 && b >= 0 && a < m.rows && b < m.cols;
  return (
    <Frame label="Maze V2 state: agent cell, goal cell and blocked neighbours">
      {Array.from({ length: m.rows }, (_, i) => Array.from({ length: m.cols }, (_, j) => (
        <rect key={`${i},${j}`} x={ox + j * cell} y={oy + i * cell} width={cell} height={cell} fill={walls.has(`${i},${j}`) ? '#1e293b' : '#f1f5f9'} stroke="#e2e8f0" strokeWidth={0.5} />)))}
      {inGrid(gr, gc) && <rect x={ox + gc * cell + 2} y={oy + gr * cell + 2} width={cell - 4} height={cell - 4} fill="#22c55e" opacity={0.85} />}
      <circle cx={ox + c * cell + cell / 2} cy={oy + r * cell + cell / 2} r={cell * 0.32} fill="#2563eb" />
      {([[-1, 0], [1, 0], [0, -1], [0, 1]] as const).map(([dr, dc], k) => blocked[k] ? (
        <rect key={k} x={ox + c * cell + (dc === 1 ? cell - 3 : dc === -1 ? 0 : 3)} y={oy + r * cell + (dr === 1 ? cell - 3 : dr === -1 ? 0 : 3)} width={dc === 0 ? cell - 6 : 3} height={dr === 0 ? cell - 6 : 3} fill="#dc2626" />) : null)}
      <text x={8} y={14} fontSize={11} fill="#334155">agent cell (row {r}, col {c}) · goal cell (row {gr}, col {gc}) · red edges = blocked neighbours · reconstructed from the vector</text>
    </Frame>
  );
}

function MountainCarDrawing({ o }: { o: number[] }) {
  const pos = o[0], vel = o[1];
  const hy = (p: number) => 150 - (Math.sin(3 * p) * 0.45 + 0.55) * 100;
  const hx = (p: number) => 30 + ((p + 1.2) / 1.8) * 350;
  const pts = Array.from({ length: 80 }, (_, i) => { const p = -1.2 + (i / 79) * 1.8; return `${hx(p)},${hy(p)}`; }).join(' ');
  return (
    <Frame label="MountainCar state: car position and velocity on the hill">
      <polyline points={pts} fill="none" stroke="#64748b" strokeWidth={2} />
      <line x1={hx(0.5)} x2={hx(0.5)} y1={hy(0.5)} y2={hy(0.5) - 28} stroke="#16a34a" strokeWidth={2} /><polygon points={`${hx(0.5)},${hy(0.5) - 28} ${hx(0.5) + 14},${hy(0.5) - 22} ${hx(0.5)},${hy(0.5) - 16}`} fill="#16a34a" />
      <circle cx={hx(pos)} cy={hy(pos) - 8} r={8} fill="#334155" />
      <line x1={hx(pos)} y1={hy(pos) - 8} x2={hx(pos) + (vel / 0.07) * 40} y2={hy(pos) - 8} stroke="#4f46e5" strokeWidth={2.5} />
      <text x={8} y={16} fontSize={11} fill="#334155">car position {pos.toFixed(3)} · velocity {vel.toFixed(4)}/step (blue arrow) · green flag = goal (0.5)</text>
    </Frame>
  );
}

export default function ObservationVisual({ env, raw, info }: { env: EnvSlug | string; raw: number[]; info?: ObservationInfo }) {
  const need: Record<string, number> = { cartpole: 4, lunarlander: 8, maze_v2: 8, mountaincar: 2 };
  if (!(env in need)) return <div className="muted p-4">No visualisation is defined for this environment.</div>;
  if (raw.length !== need[env] || raw.some((v) => !Number.isFinite(v))) return <div className="muted p-4 bg-slate-50 border border-slate-200 rounded-lg">Enter {need[env]} valid numbers to see the observation drawn.</div>;
  if (env === 'cartpole') return <CartPoleDrawing o={raw} />;
  if (env === 'lunarlander') return <LunarLanderDrawing o={raw} />;
  if (env === 'maze_v2') return <MazeDrawing o={raw} info={info} />;
  return <MountainCarDrawing o={raw} />;
}
