import { PageHeader } from '../components/ui';
import { COMPARE_TABLE, DEMO_STEPS, GLOSSARY, SECTIONS } from '../content/methodology';

const Box = ({ x, y, w = 110, t, c = '#e0e7ff' }: { x: number; y: number; w?: number; t: string; c?: string }) => (
  <g><rect x={x} y={y} width={w} height={44} rx={6} fill={c} stroke="#475569" /><foreignObject x={x} y={y} width={w} height={44}><div style={{ fontSize: 11, textAlign: 'center', padding: 4, lineHeight: 1.15 }}>{t}</div></foreignObject></g>
);
const Arrow = ({ x1, y1, x2, y2 }: { x1: number; y1: number; x2: number; y2: number }) => <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#475569" strokeWidth="1.5" markerEnd="url(#ar)" />;
const Defs = () => <defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#475569" /></marker></defs>;

function HqdqnDiagram() {
  const t = ['Observation', 'Preprocess / encode (classical)', 'Quantum encoding', 'Parameterized circuit', 'Measurement', 'Decode (classical)', 'Q-values'];
  return (
    <svg viewBox="0 0 900 90" className="w-full" role="img" aria-label="HQDQN pipeline diagram"><Defs />
      {t.map((s, i) => <g key={s}><Box x={5 + i * 128} y={20} w={110} t={s} c={i >= 2 && i <= 4 ? '#ede9fe' : '#e0f2fe'} />{i < t.length - 1 && <Arrow x1={115 + i * 128} y1={42} x2={133 + i * 128} y2={42} />}</g>)}
      <text x="5" y="80" fontSize="10" fill="#475569">Purple = quantum-circuit portion (executed as the backend reports). Layout is generic — [[FILL IN]] to match the actual implementation.</text>
    </svg>
  );
}
function SystemDiagram() {
  return (
    <svg viewBox="0 0 720 150" className="w-full" role="img" aria-label="System architecture diagram"><Defs />
      <Box x={10} y={50} w={150} t="React frontend (this app)" c="#e0e7ff" />
      <Box x={280} y={50} w={150} t="HTTP + SSE/WebSocket API (/api/*)" c="#fef3c7" />
      <Box x={550} y={10} w={150} t="Python UH-QDQN project: algorithms, training, evaluation" c="#dcfce7" />
      <Box x={550} y={95} w={150} t="Environments, checkpoints, experiment logs, quantum circuit" c="#dcfce7" />
      <Arrow x1={160} y1={72} x2={280} y2={72} /><Arrow x1={430} y1={65} x2={550} y2={32} /><Arrow x1={430} y1={80} x2={550} y2={117} />
    </svg>
  );
}

export default function About() {
  return (
    <div className="max-w-5xl">
      <PageHeader title="About & Methodology" sub="Academic overview of the project. Items marked [[FILL IN]] are unconfirmed and must be completed by the project team." />
      <nav aria-label="Sections" className="card mb-4 text-sm flex flex-wrap gap-x-4 gap-y-1 secondary">{SECTIONS.map((s) => <a key={s.id} className="text-indigo-700 underline" href={`#/about`} onClick={(e) => { e.preventDefault(); document.getElementById(s.id)?.scrollIntoView({ behavior: 'smooth' }); }}>{s.title}</a>)}</nav>
      <div className="space-y-4">
        {SECTIONS.map((s) => (
          <section key={s.id} id={s.id} className="card">
            <h2 className="h2">{s.title}</h2>
            {s.body.map((p, i) => <p key={i} className="text-sm mb-2">{p.split(/(\[\[FILL IN\]\])/).map((x, j) => x === '[[FILL IN]]' ? <mark key={j} className="bg-yellow-200 px-1 rounded">[[FILL IN]]</mark> : x)}</p>)}
            {s.id === 'compare' && <div className="overflow-x-auto"><table className="tbl"><thead><tr>{COMPARE_TABLE.head.map((h) => <th key={h}>{h}</th>)}</tr></thead><tbody>{COMPARE_TABLE.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c.split(/(\[\[FILL IN\]\])/).map((x, k) => x === '[[FILL IN]]' ? <mark key={k} className="bg-yellow-200 px-1 rounded">[[FILL IN]]</mark> : x)}</td>)}</tr>)}</tbody></table></div>}
            {s.id === 'hqdqn' && <><div className="label mt-2">9. HQDQN architecture diagram</div><HqdqnDiagram /></>}
            {s.id === 'experiments' && <><div className="label mt-2">10. Overall system architecture</div><SystemDiagram /></>}
          </section>
        ))}
        <section className="card"><h2 className="h2">15. Glossary</h2><dl className="text-sm grid md:grid-cols-2 gap-x-6 gap-y-2">{GLOSSARY.map(([k, v]) => <div key={k}><dt className="font-semibold">{k}</dt><dd className="text-slate-600">{v}</dd></div>)}</dl></section>
        <section className="card"><h2 className="h2">16. Guided examiner demonstration</h2><ol className="list-decimal pl-5 text-sm space-y-1">{DEMO_STEPS.map((s) => <li key={s}>{s}</li>)}</ol></section>
      </div>
    </div>
  );
}
