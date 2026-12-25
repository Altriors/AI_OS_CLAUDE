import { useEffect, useMemo, useState } from 'react';
import { useApi, useQ } from '../api';
import { useApp } from '../store';
import type { AlgoId } from '../api/types';
import { ALGO_IDS, ENVIRONMENTS, algoName } from '../config/registry';
import { Async, DataSourceBadge, Empty, ErrorBox, Field, PageHeader, Stat } from '../components/ui';
import { MiniChart } from '../components/charts';
import { trackRun } from '../trainingManager';
import { download, fmt, fmtTime, movingAvg } from '../lib';

export default function Training() {
  const api = useApi();
  const { runs, activeRunId, setActiveRun, presets, savePreset, deletePreset, smoothing, setSmoothing, resumeFrom, setResumeFrom } = useApp();
  const [algo, setAlgo] = useState<AlgoId>('dqn');
  const [env, setEnv] = useState('CartPole-v1');
  const [vals, setVals] = useState<Record<string, unknown>>({});
  const [err, setErr] = useState<unknown>(null);
  const [presetName, setPresetName] = useState('');
  const schema = useQ(['schema', algo, env], (a) => a.configSchema(algo, env));
  const models = useQ(['models'], (a) => a.models());
  const [ckpt, setCkpt] = useState('');

  useEffect(() => { if (resumeFrom) { setCkpt(resumeFrom.modelId); setResumeFrom(null); } }, [resumeFrom, setResumeFrom]);
  useEffect(() => {
    if (schema.data) setVals(Object.fromEntries(schema.data.fields.map((f) => [f.key, f.default])));
  }, [schema.data]);
  const groups = useMemo(() => {
    const g: Record<string, NonNullable<typeof schema.data>['fields']> = {};
    schema.data?.fields.forEach((f) => (g[f.group ?? 'General'] ||= []).push(f));
    return g;
  }, [schema.data]);

  const run = activeRunId ? runs[activeRunId] : undefined;
  const last = run?.events[run.events.length - 1];
  const chart = useMemo(() => {
    if (!run) return [];
    const rew = movingAvg(run.events.map((e) => e.episodeReward ?? NaN), 1);
    const ma = movingAvg(rew.map((x) => (Number.isNaN(x) ? 0 : x)), Math.max(1, smoothing * 5));
    return run.events.map((e, i) => ({ step: e.step, reward: e.episodeReward, ma: ma[i], loss: e.loss, epsilon: e.epsilon, meanQ: e.meanQ, td: e.tdError ?? e.gradNorm, sps: e.stepsPerSec, buf: e.bufferFill, eval: e.evalReward }));
  }, [run, smoothing]);

  const start = async () => {
    try {
      setErr(null);
      const resume = ckpt ? { resumeFromModelId: ckpt } : {};
      const r = await api.startTraining({ algorithm: algo, environment: env, config: vals, ...resume });
      trackRun(api, r.runId, algo, env);
    } catch (e) { setErr(e); }
  };
  const ctl = (a: 'pause' | 'resume' | 'stop') => run && api.trainingControl(run.id, a).catch(setErr);
  const importJson = (f: File) => f.text().then((t) => { const j = JSON.parse(t); if (j.algorithm) setAlgo(j.algorithm); if (j.environment) setEnv(j.environment); setVals(j.values ?? {}); });
  const canResume = run?.status === 'paused';

  return (
    <div>
      <PageHeader title="Training Dashboard" sub="Training is executed by the Python backend. This page only configures runs and displays streamed metrics." source={last?.source} />
      <div className="grid xl:grid-cols-3 gap-4">
        <section className="card space-y-3">
          <h2 className="h2">Configuration</h2>
          <div className="grid grid-cols-2 gap-2">
            <Field label="Algorithm"><select className="input" value={algo} onChange={(e) => setAlgo(e.target.value as AlgoId)}>{ALGO_IDS.map((a) => <option key={a} value={a}>{algoName(a)}</option>)}</select></Field>
            <Field label="Environment"><select className="input" value={env} onChange={(e) => setEnv(e.target.value)}>{ENVIRONMENTS.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}</select></Field>
          </div>
          <Async q={schema} isEmpty={(d) => !d.fields.length} empty={<Empty title="Backend exposes no config fields for this algorithm" />}>
            {() => (
              <div className="space-y-3 max-h-[28rem] overflow-auto pr-1">
                {Object.entries(groups).map(([g, fs]) => (
                  <fieldset key={g} className="border border-slate-200 rounded p-2">
                    <legend className="text-xs font-semibold px-1">{g}</legend>
                    <div className="grid grid-cols-2 gap-2">
                      {fs.map((f) => (
                        <Field key={f.key} label={f.label}>
                          {f.type === 'boolean' ? <input type="checkbox" checked={!!vals[f.key]} onChange={(e) => setVals({ ...vals, [f.key]: e.target.checked })} />
                            : f.type === 'select' ? <select className="input" value={String(vals[f.key] ?? '')} onChange={(e) => setVals({ ...vals, [f.key]: e.target.value })}>{f.options?.map((o) => <option key={o}>{o}</option>)}</select>
                              : <input className="input" type={f.type === 'string' ? 'text' : 'number'} min={f.min} max={f.max} step={f.step ?? (f.type === 'integer' ? 1 : 'any')} value={String(vals[f.key] ?? '')} onChange={(e) => setVals({ ...vals, [f.key]: f.type === 'string' ? e.target.value : Number(e.target.value) })} />}
                          {f.help && <span className="text-xs text-slate-500">{f.help}</span>}
                        </Field>
                      ))}
                    </div>
                  </fieldset>
                ))}
              </div>
            )}
          </Async>
          <Field label="Resume from checkpoint / model (optional)">
            <select className="input" value={ckpt} onChange={(e) => setCkpt(e.target.value)}>
              <option value="">(start fresh)</option>
              {!(models.data?.items ?? []).some((m) => m.resumable && m.algorithm === algo) && <option value="" disabled>No interrupted live run for this algorithm</option>}
              {(models.data?.items ?? []).filter((m) => m.resumable && m.algorithm === algo).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
            </select>
          </Field>
          <div className="flex gap-2 flex-wrap">
            <button className="btn btn-primary" onClick={start} disabled={!schema.data}>Start</button>
            <button className="btn" disabled={run?.status !== 'running'} onClick={() => ctl('pause')}>Pause</button>
            <button className="btn" disabled={!canResume} onClick={() => ctl('resume')}>Resume</button>
            <button className="btn btn-danger" disabled={!run || !['running', 'paused'].includes(run.status)} onClick={() => ctl('stop')}>Stop</button>
          </div>
          {!!err && <ErrorBox error={err} />}
          <div className="border-t pt-2 space-y-2 secondary">
            <div className="label">Presets</div>
            <div className="flex gap-2"><input className="input" placeholder="preset name" value={presetName} onChange={(e) => setPresetName(e.target.value)} /><button className="btn" disabled={!presetName} onClick={() => { savePreset({ name: presetName, algorithm: algo, environment: env, values: vals }); setPresetName(''); }}>Save</button></div>
            {presets.map((p) => <div key={p.name} className="flex justify-between text-sm"><button className="underline text-indigo-700" onClick={() => { setAlgo(p.algorithm as AlgoId); setEnv(p.environment); setTimeout(() => setVals(p.values), 400); }}>{p.name} <span className="muted">({p.algorithm}, {p.environment})</span></button><button className="text-red-600" aria-label={`Delete preset ${p.name}`} onClick={() => deletePreset(p.name)}>✕</button></div>)}
            <div className="flex gap-2 items-center">
              <button className="btn" onClick={() => download('uh-qdqn-config.json', JSON.stringify({ algorithm: algo, environment: env, values: vals }, null, 2), 'application/json')}>Export JSON</button>
              <label className="btn cursor-pointer">Import JSON<input type="file" accept=".json" hidden onChange={(e) => e.target.files?.[0] && importJson(e.target.files[0])} /></label>
            </div>
          </div>
        </section>

        <section className="xl:col-span-2 space-y-3">
          <div className="flex gap-2 flex-wrap items-center">
            {Object.values(runs).map((r) => <button key={r.id} onClick={() => setActiveRun(r.id)} className={`btn ${r.id === activeRunId ? '!bg-indigo-600 !text-white' : ''}`}>{r.id} · {algoName(r.algorithm)} · {r.status}</button>)}
            <label className="text-sm ml-auto">Smoothing <input type="range" min={1} max={10} value={smoothing} onChange={(e) => setSmoothing(Number(e.target.value))} /></label>
          </div>
          {!run ? <Empty title="No training run">Configure and press Start. Runs are streamed from the backend and persist while you navigate.</Empty> : (
            <>
              <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                <Stat label="Status" value={run.status} sub={`stream: ${run.stream}`} />
                <Stat label="Progress" value={last?.totalSteps ? `${((last.step / last.totalSteps) * 100).toFixed(0)}%` : '—'} sub={`${last?.step ?? 0}${last?.totalSteps ? ` / ${last.totalSteps}` : ''} steps`} />
                <Stat label="Elapsed / ETA" value={fmtTime(last?.elapsedSec)} sub={`ETA ${fmtTime(last?.etaSec)}`} />
                <Stat label="Steps/s · Buffer" value={`${fmt(last?.stepsPerSec, 0)} · ${last?.bufferFill !== undefined ? (last.bufferFill * 100).toFixed(0) + '%' : '—'}`} />
              </div>
              {last && <div className="h-2 bg-slate-200 rounded" role="progressbar" aria-valuenow={last.totalSteps ? (last.step / last.totalSteps) * 100 : 0}><div className="h-2 bg-indigo-600 rounded" style={{ width: `${last.totalSteps ? (last.step / last.totalSteps) * 100 : 0}%` }} /></div>}
              {run.stream === 'lost' && <div role="alert" className="text-sm bg-red-50 border border-red-300 rounded p-2">Stream lost — showing last received data; reconnecting.</div>}
              <div className="grid md:grid-cols-2 gap-3">
                <MiniChart title="Episode reward & moving average" data={chart} keys={[{ key: 'reward', color: '#94a3b8', name: 'episode' }, { key: 'ma', color: '#4f46e5', name: 'moving avg' }]} />
                <MiniChart title="Evaluation reward" data={chart} keys={[{ key: 'eval', color: '#059669' }]} />
                <MiniChart title="Training loss" data={chart} keys={[{ key: 'loss', color: '#dc2626' }]} />
                <MiniChart title="Epsilon" data={chart} keys={[{ key: 'epsilon', color: '#d97706' }]} />
                <MiniChart title="Mean Q-value" data={chart} keys={[{ key: 'meanQ', color: '#7c3aed' }]} />
                <MiniChart title="TD error / gradient norm" data={chart} keys={[{ key: 'td', color: '#0891b2' }]} />
              </div>
              <div className="card !p-3"><div className="flex justify-between"><div className="text-xs font-semibold">Backend log</div>{last && <DataSourceBadge source={last.source} />}</div>
                <pre className="text-xs font-mono max-h-40 overflow-auto bg-slate-900 text-slate-100 rounded p-2 mt-1">{run.log.length ? run.log.slice(-100).join('\n') : 'No log output received.'}</pre></div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
