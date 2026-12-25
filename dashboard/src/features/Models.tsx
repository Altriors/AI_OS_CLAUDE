import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useApi, useQ } from '../api';
import { useApp } from '../store';
import type { ExpCategory, ModelRecord } from '../api/types';
import { ALGO_IDS, ENVIRONMENTS, algoName, isHybridAlgo } from '../config/registry';
import { AlgoTag, Async, DataSourceBadge, Empty, PageHeader } from '../components/ui';
import { fmt, fmtBytes } from '../lib';
import { useQueryClient } from '@tanstack/react-query';

const STATUS: Record<string, string> = { available: 'bg-emerald-50 text-emerald-700 border-emerald-300', missing: 'bg-red-50 text-red-700 border-red-300', incompatible: 'bg-orange-50 text-orange-700 border-orange-300' };

export default function Models() {
  const api = useApi(); const nav = useNavigate(); const qc = useQueryClient();
  const { loadedModelId, setLoadedModel, setWatchSel, sendToQuantum, setResumeFrom, compareSel, setCompareSel } = useApp();
  const q = useQ(['models'], (a) => a.models());
  const [search, setSearch] = useState(''); const [algo, setAlgo] = useState(''); const [env, setEnv] = useState(''); const [seed, setSeed] = useState(''); const [cat, setCat] = useState('');
  const [sort, setSort] = useState<keyof ModelRecord>('name'); const [detail, setDetail] = useState<ModelRecord | null>(null);
  const [msg, setMsg] = useState('');
  const ckpts = useQ(['ckpt', detail?.id], (a) => a.checkpoints(detail!.id), { enabled: !!detail });

  const load = async (m: ModelRecord) => {
    try { await api.loadModel(m.id); setLoadedModel(m.id); qc.invalidateQueries({ queryKey: ['health'] }); setWatchSel({ algorithm: m.algorithm, environment: m.environment, modelId: m.id, seed: m.seed ?? 0 }); nav('/watch'); } catch (e) { setMsg(`Load failed: ${(e as Error).message}`); }
  };

  return (
    <div>
      <PageHeader title="Models & Checkpoints" sub="Registry of models reported by the backend. Missing or incompatible files are flagged and cannot be loaded." />
      <Async q={q} isEmpty={(d) => !d.items.length} empty={<Empty title="No models registered">The backend reported no models. Train a model or enable Demo Data.</Empty>}>
        {(d) => {
          const seeds = [...new Set(d.items.map((m) => m.seed).filter((s) => s !== undefined))];
          const items = d.items.filter((m) =>
            (!algo || m.algorithm === algo) && (!env || m.environment === env) && (!seed || String(m.seed) === seed) && (!cat || m.experimentCategory === cat) &&
            (!search || `${m.name} ${m.id} ${m.path}`.toLowerCase().includes(search.toLowerCase()))
          ).sort((a, b) => String(a[sort] ?? '').localeCompare(String(b[sort] ?? ''), undefined, { numeric: true }));
          return (
            <div className="space-y-3">
              <div className="card flex flex-wrap gap-3 items-end">
                <div><span className="label">Search</span><input className="input" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="name, id, path" /></div>
                <div><span className="label">Algorithm</span><select className="input" value={algo} onChange={(e) => setAlgo(e.target.value)}><option value="">All</option>{ALGO_IDS.map((a) => <option key={a} value={a}>{algoName(a)}</option>)}</select></div>
                <div><span className="label">Environment</span><select className="input" value={env} onChange={(e) => setEnv(e.target.value)}><option value="">All</option>{ENVIRONMENTS.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}</select></div>
                <div><span className="label">Seed</span><select className="input" value={seed} onChange={(e) => setSeed(e.target.value)}><option value="">All</option>{seeds.map((s) => <option key={s}>{s}</option>)}</select></div>
                <div><span className="label">Category</span><select className="input" value={cat} onChange={(e) => setCat(e.target.value as ExpCategory)}><option value="">All</option><option value="pilot">Pilot</option><option value="ablation">Ablation</option><option value="benchmark">Benchmark</option></select></div>
                <div><span className="label">Sort by</span><select className="input" value={sort} onChange={(e) => setSort(e.target.value as keyof ModelRecord)}>{['name', 'algorithm', 'environment', 'steps', 'seed', 'createdAt', 'evalMean', 'status'].map((k) => <option key={k}>{k}</option>)}</select></div>
                {msg && <span className="text-sm" role="status">{msg}</span>}
              </div>
              <div className="card overflow-x-auto">
                <table className="tbl">
                  <thead><tr><th>Model</th><th>Algorithm</th><th>Environment</th><th>Steps</th><th>Episodes</th><th>Seed</th><th>Created</th><th>Eval (mean ± std, n)</th><th>Size</th><th>Path</th><th>Status</th><th>Actions</th></tr></thead>
                  <tbody>{items.map((m) => (
                    <tr key={m.id} className={loadedModelId === m.id ? 'bg-indigo-50' : ''}>
                      <td><button className="text-indigo-700 underline" onClick={() => setDetail(m)}>{m.name}</button> <DataSourceBadge source={m.source} />{m.provenance && <span className="pill border-emerald-500 text-emerald-700 ml-1" title={m.selection ?? m.statusNote ?? ''}>{m.provenance}</span>}{loadedModelId === m.id && <span className="pill border-indigo-400 text-indigo-700 ml-1">LOADED</span>}</td>
                      <td><AlgoTag id={m.algorithm} /></td><td>{m.environment}</td><td>{m.steps ?? '—'}</td><td>{m.episodes ?? '—'}</td><td>{m.seed ?? '—'}</td><td>{m.createdAt?.slice(0, 10) ?? '—'}</td>
                      <td>{m.evalMean !== undefined ? `${fmt(m.evalMean)} ± ${fmt(m.evalStd)} (n=${m.evalEpisodes ?? '?'})` : '—'}</td><td>{fmtBytes(m.sizeBytes)}</td><td className="font-mono text-xs max-w-[12rem] truncate" title={m.path}>{m.path ?? '—'}</td>
                      <td><span className={`pill ${STATUS[m.status]}`}>{m.status}</span></td>
                      <td><div className="flex gap-1 flex-wrap">
                        <button className="btn" disabled={m.status !== 'available'} title="Load this model and open it in Theatre" onClick={() => load(m)}>Load</button>
                        <button className="btn" disabled={m.status !== 'available'} onClick={() => { setWatchSel({ algorithm: m.algorithm, environment: m.environment, modelId: m.id, seed: m.seed ?? 0 }); nav('/watch'); }}>Watch</button>
                        {isHybridAlgo(m.algorithm) && <button className="btn" disabled={m.status !== 'available'} onClick={() => { sendToQuantum(null, m.id); nav('/quantum'); }}>Quantum</button>}
                        <button className="btn" disabled={!m.resumable} title={m.resumeNote ?? 'Only interrupted live training runs can be resumed'} onClick={() => { setResumeFrom({ modelId: m.id }); nav('/train'); }}>Resume</button>
                        <button className="btn" onClick={() => setCompareSel({ environment: m.environment, runIds: [...new Set([...(compareSel.environment === m.environment ? compareSel.runIds : []), m.id])] })}>+Compare</button>
                      </div></td>
                    </tr>))}</tbody>
                </table>
                {!items.length && <Empty title="No models match the filters" />}
                {compareSel.runIds.length > 0 && <div className="mt-2 text-sm">Comparison selection: {compareSel.runIds.join(', ')} <button className="btn ml-2" onClick={() => nav('/compare')}>Open Comparison →</button></div>}
              </div>
              {detail && (
                <div className="card">
                  <div className="flex justify-between"><h2 className="h2">{detail.name} — details</h2><button className="btn" onClick={() => setDetail(null)}>Close</button></div>
                  <div className="grid md:grid-cols-2 gap-4">
                    <div><div className="label">Configuration</div><pre className="text-xs bg-slate-900 text-slate-100 rounded p-2 overflow-auto max-h-60">{detail.config ? JSON.stringify(detail.config, null, 2) : 'No configuration reported.'}</pre></div>
                    <div><div className="label">Checkpoints</div>
                      <Async q={ckpts} isEmpty={(c) => !c.items.length} empty={<Empty title="No checkpoints listed" />}>
                        {(c) => <table className="tbl"><thead><tr><th>Step</th><th>Path</th><th>Size</th><th>Status</th></tr></thead><tbody>{c.items.map((k) => <tr key={k.id}><td>{k.step ?? '—'}</td><td className="font-mono text-xs">{k.path}</td><td>{fmtBytes(k.sizeBytes)}</td><td><span className={`pill ${STATUS[k.status]}`}>{k.status}</span></td></tr>)}</tbody></table>}
                      </Async></div>
                  </div>
                </div>
              )}
            </div>
          );
        }}
      </Async>
    </div>
  );
}
