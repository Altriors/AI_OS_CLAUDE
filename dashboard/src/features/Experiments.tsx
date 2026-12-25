import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useQ } from '../api';
import { useApp } from '../store';
import type { ExpCategory, ExperimentRecord } from '../api/types';
import { AlgoTag, Async, DataSourceBadge, Empty, PageHeader } from '../components/ui';
import { download, flatten, fmt, toCSV } from '../lib';
import { MiniChart } from '../components/charts';

const CATS: { id: ExpCategory; label: string; note: string }[] = [
  { id: 'pilot', label: 'Pilot Experiments', note: 'Exploratory runs used to debug and tune. Not intended for headline results.' },
  { id: 'ablation', label: 'Ablation Studies', note: 'Vary one factor at a time to see its effect on outcome metrics.' },
  { id: 'benchmark', label: 'Formal Benchmark Experiments', note: 'Intended for headline research results. Shown only if the backend reports them — nothing is assumed complete.' },
];

function toMd(e: ExperimentRecord) {
  return `# ${e.name}\n\n- ID: ${e.id}\n- Category: ${e.category}\n- Date: ${e.date ?? 'n/a'}\n- Status: ${e.status}\n- Algorithms: ${e.algorithms.join(', ')}\n- Environments: ${e.environments.join(', ')}\n- Seeds: ${e.seeds.length} (${e.seeds.join(', ')})\n\n## Results\n\n| Algorithm | Environment | Mean | Std | Seeds | Eval episodes |\n|---|---|---|---|---|---|\n${(e.finalResults ?? []).map((r) => `| ${r.algorithm} | ${r.environment} | ${fmt(r.mean)} | ${fmt(r.std)} | ${r.seeds} | ${r.evalEpisodes} |`).join('\n')}\n\n## Config\n\n\`\`\`json\n${JSON.stringify(e.config ?? {}, null, 2)}\n\`\`\`\n`;
}

export default function Experiments() {
  const q = useQ(['experiments', 'all'], (a) => a.experiments());
  const nav = useNavigate();
  const { setCompareSel } = useApp();
  const [cat, setCat] = useState<ExpCategory>('pilot');
  const [open, setOpen] = useState<ExperimentRecord | null>(null);
  const [cmp, setCmp] = useState<string[]>([]);

  return (
    <div>
      <PageHeader title="Experiments" sub="Experiment history grouped by purpose. Only experiments reported by the backend are listed." />
      <div className="flex gap-2 mb-3 flex-wrap" role="tablist">{CATS.map((c) => <button key={c.id} role="tab" aria-selected={cat === c.id} onClick={() => { setCat(c.id); setOpen(null); }} className={`btn ${cat === c.id ? '!bg-indigo-600 !text-white' : ''}`}>{c.label}</button>)}</div>
      <p className="muted mb-3">{CATS.find((c) => c.id === cat)!.note}</p>
      <Async q={q} isEmpty={(d) => !d.items.length} empty={<Empty title="No experiments reported">The backend returned no experiments.</Empty>}>
        {(d) => {
          const items = d.items.filter((e) => e.category === cat);
          if (!items.length) return <Empty title={`No ${CATS.find((c) => c.id === cat)!.label.toLowerCase()} recorded`}>{cat === 'benchmark' ? 'No formal benchmark has been reported by the backend. Do not assume one has been completed.' : 'Nothing recorded in this category.'}</Empty>;
          const sel = d.items.filter((e) => cmp.includes(e.id));
          return (
            <div className="space-y-3">
              <div className="card overflow-x-auto">
                <table className="tbl"><thead><tr><th></th><th>ID</th><th>Name</th><th>Date</th><th>Status</th><th>Algorithms</th><th>Environments</th><th>Seeds</th><th></th></tr></thead>
                  <tbody>{items.map((e) => (
                    <tr key={e.id}><td><input type="checkbox" aria-label={`Select ${e.id} for comparison`} checked={cmp.includes(e.id)} onChange={(ev) => setCmp(ev.target.checked ? [...cmp, e.id] : cmp.filter((x) => x !== e.id))} /></td>
                      <td>{e.id} <DataSourceBadge source={e.source} /></td><td>{e.name}</td><td>{e.date ?? '—'}</td><td>{e.status}</td>
                      <td className="space-x-1">{e.algorithms.map((a) => <AlgoTag key={a} id={a} />)}</td><td>{e.environments.join(', ')}</td><td>{e.seeds.length}</td>
                      <td><button className="btn" onClick={() => setOpen(e)}>Open</button></td></tr>))}</tbody></table>
              </div>
              {sel.length >= 2 && <ConfigDiff exps={sel} />}
              {open && <Detail e={open} onClose={() => setOpen(null)} onCompare={() => { setCompareSel({ environment: open.environments[0], runIds: open.runIds ?? [] }); nav('/compare'); }} />}
            </div>
          );
        }}
      </Async>
    </div>
  );
}

function ConfigDiff({ exps }: { exps: ExperimentRecord[] }) {
  const flat = exps.map((e) => flatten(e.config ?? {}));
  const keys = [...new Set(flat.flatMap((f) => Object.keys(f)))].sort();
  return (
    <div className="card overflow-x-auto"><h2 className="h2">Configuration comparison (differences highlighted)</h2>
      <table className="tbl"><thead><tr><th>Parameter</th>{exps.map((e) => <th key={e.id}>{e.id}</th>)}</tr></thead>
        <tbody>{keys.map((k) => { const vals = flat.map((f) => f[k] ?? '—'); const diff = new Set(vals).size > 1; return <tr key={k} className={diff ? 'bg-yellow-50' : ''}><td className="font-mono text-xs">{k}</td>{vals.map((v, i) => <td key={i} className={diff ? 'font-semibold' : ''}>{v}</td>)}</tr>; })}</tbody></table></div>
  );
}

function Detail({ e, onClose, onCompare }: { e: ExperimentRecord; onClose: () => void; onCompare: () => void }) {
  const metrics = useQ(['expmetrics', e.id], (a) => a.experimentMetrics(e.id));
  const rows = (e.finalResults ?? []).map((r) => ({ algorithm: r.algorithm, environment: r.environment, mean: r.mean, std: r.std, seeds: r.seeds, eval_episodes: r.evalEpisodes, factor: r.factorValue ?? '' }));
  const curves = metrics.data?.items[0]?.curve.map((c) => ({ step: c.step, reward: c.reward })) ?? [];
  return (
    <div className="card space-y-3">
      <div className="flex justify-between flex-wrap gap-2"><h2 className="h2">{e.name}</h2>
        <div className="flex gap-2 flex-wrap secondary">
          <button className="btn" onClick={onCompare}>Open runs in Comparison</button>
          <button className="btn" onClick={() => download(`${e.id}.json`, JSON.stringify(e, null, 2), 'application/json')}>JSON</button>
          <button className="btn" onClick={() => download(`${e.id}.csv`, toCSV(rows), 'text/csv')}>CSV</button>
          <button className="btn" onClick={() => download(`${e.id}.md`, toMd(e), 'text/markdown')}>Markdown</button>
          <button className="btn" onClick={onClose}>Close</button></div></div>
      {e.notes && <p className="muted">{e.notes}</p>}
      <div className="grid md:grid-cols-2 gap-4">
        <div><div className="label">Configuration</div><pre className="text-xs bg-slate-900 text-slate-100 rounded p-2 overflow-auto max-h-48">{JSON.stringify(e.config ?? {}, null, 2)}</pre></div>
        <div><div className="label">Hardware / software</div>{e.hardware ? <table className="tbl"><tbody>{Object.entries(e.hardware).map(([k, v]) => <tr key={k}><td>{k}</td><td>{v}</td></tr>)}</tbody></table> : <div className="muted">Not reported.</div>}</div>
      </div>
      <div><div className="label">{e.category === 'ablation' && e.changedFactor ? `Final results — changed factor: ${e.changedFactor}` : 'Final results'}</div>
        {rows.length ? <table className="tbl"><thead><tr><th>Algorithm</th><th>Environment</th>{e.category === 'ablation' && <th>Factor value</th>}<th>Mean</th><th>Std</th><th>Seeds (n)</th><th>Eval episodes</th></tr></thead>
          <tbody>{rows.map((r, i) => <tr key={i}><td><AlgoTag id={r.algorithm} /></td><td>{r.environment}</td>{e.category === 'ablation' && <td>{r.factor || '—'}</td>}<td>{fmt(r.mean)}</td><td>{fmt(r.std)}</td><td>{r.seeds}{r.seeds < 5 && <span className="pill ml-1 bg-orange-50 text-orange-700 border-orange-300">small n</span>}</td><td>{r.eval_episodes}</td></tr>)}</tbody></table> : <div className="muted">No final results reported.</div>}</div>
      <div className="grid md:grid-cols-2 gap-4">
        <Async q={metrics} isEmpty={(m) => !m.items.length} empty={<div className="muted">No training curves reported.</div>}>{() => <MiniChart title={`Training curve (${metrics.data!.items[0].runId})`} data={curves} keys={[{ key: 'reward', color: '#4f46e5' }]} />}</Async>
        <div className="text-sm space-y-2"><div><b>Checkpoints:</b> {e.checkpoints?.join(', ') || 'none reported'}</div><div><b>Logs / artifacts:</b> {e.artifacts?.length ? e.artifacts.map((a) => `${a.name} (${a.path})`).join(', ') : 'none reported'}</div></div>
      </div>
    </div>
  );
}
