import { useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { envLabel, fmt, fmtDur, fmtInt, fmtPct, STATUS_FILL, STATUS_ORDER, useCurves, useMatrix, usePlans, useResults, type Matrix, type MatrixCell, type ResultRow, type ResultRun, type Results, type RunStatus } from '../api/monitor';
import { KindBadge, ProgressBar, StatusBadge, StatusSegments } from '../components/monitorUi';
import { PageHeader, SeedCaution, Stat } from '../components/ui';
import { algoColor, algoName } from '../config/registry';

const TABS = ['overview', 'matrix', 'algorithms', 'environments', 'history'] as const;
type Tab = (typeof TABS)[number];
const TAB_LABEL: Record<Tab, string> = { overview: 'Overview', matrix: 'Run matrix', algorithms: 'Algorithm comparison', environments: 'Environment analysis', history: 'Experiment history' };
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);

function Banner({ kind, name }: { kind: string; name: string }) {
  return kind === 'formal' ? (
    <div className="rounded border border-indigo-300 bg-indigo-50 text-indigo-900 text-sm px-3 py-2 mb-3"><b>FORMAL BENCHMARK</b> ({name}) — seeds 0–4, full per-environment budgets. These results are the primary evidence for conclusions. It is started only by you (<code>--authorize-formal</code>); this page just observes.</div>
  ) : (
    <div className="rounded border border-slate-300 bg-slate-50 text-slate-800 text-sm px-3 py-2 mb-3"><b>PILOT — historical, short-budget runs</b> ({name}). Pilot results are NOT evidence for the final conclusions and cannot predict formal results (the pilot trains every environment for far fewer steps). They are kept separate from the formal benchmark.</div>
  );
}

function Overview({ m }: { m: Matrix }) {
  const groups: [string, Matrix['byAlgorithm'], (k: string | number) => string][] = [
    ['By algorithm', m.byAlgorithm, (k) => algoName(String(k))], ['By environment', m.byEnvironment, (k) => envLabel(String(k))], ['By seed', m.bySeed, (k) => `seed ${k}`]];
  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-2">
        <Stat label="Planned experiments" value={m.total} />
        {(['completed', 'running', 'queued', 'failed', 'interrupted'] as RunStatus[]).map((s) => <Stat key={s} label={s === 'queued' ? 'Pending (queued)' : s[0].toUpperCase() + s.slice(1)} value={m.counts[s]} />)}
        <Stat label="Progress" value={`${m.pct.toFixed(1)}%`} sub="completed = 100%, running = its own %" />
      </div>
      <div className="card"><ProgressBar pct={m.pct} status={m.counts.running ? 'running' : 'completed'} />
        <p className="muted mt-2">Remaining time (approximate): <b>{m.estimate.remainingSeconds === null ? 'unknown' : fmtDur(m.estimate.remainingSeconds)}</b>{m.estimate.complete ? '' : ' (partial: no completed run to extrapolate from for ' + (m.estimate.missingReference.length ? m.estimate.missingReference.join(', ') : 'some combinations') + ')'}. {m.estimate.note}</p></div>
      {m.unexpected.length > 0 && <div className="rounded border border-amber-400 bg-amber-50 text-amber-900 text-sm px-3 py-2">{m.unexpected.length} run folder(s) exist for this experiment that are NOT in the plan (e.g. a different seed or a stray run): {m.unexpected.map((u) => `${u.algo}/${u.env}/seed ${u.seed ?? '?'}`).join(', ')}. They are not counted above.</div>}
      {m.cells.some((c) => c.configMatchesPlan === false) && <div className="rounded border border-amber-400 bg-amber-50 text-amber-900 text-sm px-3 py-2">{m.cells.filter((c) => c.configMatchesPlan === false).length} run(s) were produced with a configuration that differs from the current plan (different budget, override or code defaults). Check the run matrix before treating them as part of this benchmark.</div>}
      <div className="grid lg:grid-cols-3 gap-3">
        {groups.map(([title, rows, label]) => (
          <div key={title} className="card"><h2 className="h2">{title}</h2>
            <div className="space-y-2">{rows.map((r) => (
              <div key={String(r.key)}><div className="flex justify-between text-sm"><span>{label(r.key)}</span><span className="tabular-nums text-slate-600">{r.completed}/{r.total} done · {r.pct.toFixed(0)}%</span></div>
                <StatusSegments row={r} /></div>))}</div>
          </div>))}
      </div>
      <div className="flex gap-3 flex-wrap text-xs">{STATUS_ORDER.map((s) => <span key={s} className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded-sm" style={{ background: STATUS_FILL[s] }} />{s}</span>)}</div>
    </div>
  );
}

function MatrixView({ m }: { m: Matrix }) {
  const rows = useMemo(() => {
    const map = new Map<string, MatrixCell[]>();
    m.cells.forEach((c) => { const k = `${c.env}|${c.label}`; map.set(k, [...(map.get(k) ?? []), c]); });
    return [...map.entries()].map(([k, cells]) => ({ k, env: cells[0].env, label: cells[0].label, cells: cells.sort((a, b) => a.seed - b.seed) }));
  }, [m]);
  const seeds = [...new Set(m.cells.map((c) => c.seed))].sort((a, b) => a - b);
  return (
    <div className="card overflow-auto">
      <table className="text-sm"><thead><tr className="text-left text-xs text-slate-500"><th className="pr-4">Environment</th><th className="pr-4">Algorithm</th>{seeds.map((s) => <th key={s} className="px-1 text-center">seed {s}</th>)}</tr></thead>
        <tbody>{rows.map((r) => (
          <tr key={r.k} className="border-t border-slate-100"><td className="pr-4 py-1">{envLabel(r.env)}</td><td className="pr-4">{algoName(r.label)}</td>
            {seeds.map((s) => { const c = r.cells.find((x) => x.seed === s);
              if (!c) return <td key={s} />;
              const tip = `${algoName(c.label)} · ${envLabel(c.env)} · seed ${c.seed}\nstatus: ${c.status}${c.statusNote ? ` (${c.statusNote})` : ''}\nstep ${fmtInt(c.step)} / ${fmtInt(c.plannedSteps)}\nruntime: ${fmtDur(c.runtimeS ?? c.elapsedS)}${c.configMatchesPlan === false ? '\nCONFIG DIFFERS FROM PLAN' : ''}`;
              const inner = <span title={tip} className="block w-9 h-6 rounded relative" style={{ background: STATUS_FILL[c.status] }}>
                {c.status === 'running' || c.status === 'interrupted' ? <span className="absolute bottom-0 left-0 h-1 bg-white/80" style={{ width: `${c.pct ?? 0}%` }} /> : null}
                {c.configMatchesPlan === false && <span className="absolute -top-1 -right-1 text-[10px] bg-amber-400 rounded-full px-1">!</span>}</span>;
              return <td key={s} className="px-1 py-1">{c.runId ? <Link to={`/monitor?run=${encodeURIComponent(c.runId)}`}>{inner}</Link> : inner}</td>; })}
          </tr>))}</tbody></table>
      <div className="flex gap-3 flex-wrap text-xs mt-3">{STATUS_ORDER.map((s) => <span key={s} className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded-sm" style={{ background: STATUS_FILL[s] }} />{s} ({m.counts[s]})</span>)}<span>· click a coloured square to open that run in the Live Monitor</span></div>
    </div>
  );
}

function ErrBars({ title, data, unit, pctAxis }: { title: string; data: { name: string; algo: string; mean?: number; std?: number }[]; unit?: string; pctAxis?: boolean }) {
  return (
    <div className="card !p-3"><div className="text-xs font-semibold text-slate-600 mb-1">{title}</div>
      <div style={{ height: 180 }}><ResponsiveContainer><BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" tick={{ fontSize: 10 }} /><YAxis tick={{ fontSize: 10 }} width={48} domain={pctAxis ? [0, 1] : ['auto', 'auto']} />
        <Tooltip formatter={(v: number) => (pctAxis ? `${(v * 100).toFixed(0)}%` : `${v.toFixed(2)}${unit ?? ''}`)} />
        <Bar dataKey="mean" isAnimationActive={false}>{data.map((d) => <Cell key={d.name} fill={algoColor(d.algo)} />)}<ErrorBar dataKey="std" width={4} strokeWidth={1.2} stroke="#334155" /></Bar>
      </BarChart></ResponsiveContainer></div></div>
  );
}

function summaryFor(res: Results, env: string): ResultRow[] { return res.summary.filter((s) => s.env === env); }

function Algorithms({ res, envs }: { res: Results; envs: string[] }) {
  const seedSpread = useMemo(() => {
    const out: { env: string; algo: string; best?: ResultRun; worst?: ResultRun; n: number }[] = [];
    envs.forEach((e) => [...new Set(res.runs.filter((r) => r.env === e).map((r) => r.algo))].forEach((a) => {
      const rs = res.runs.filter((r) => r.env === e && r.algo === a && r.finalMean !== null);
      if (rs.length) out.push({ env: e, algo: a, n: rs.length, best: rs.reduce((x, y) => ((x.finalMean ?? -Infinity) >= (y.finalMean ?? -Infinity) ? x : y)), worst: rs.reduce((x, y) => ((x.finalMean ?? Infinity) <= (y.finalMean ?? Infinity) ? x : y)) });
    }));
    return out;
  }, [res, envs]);
  if (res.runs.length === 0) return <div className="card muted">No completed (verified) runs in this experiment yet, so there is nothing to compare. Missing results are never shown as zero.</div>;
  return (
    <div className="space-y-4">
      <p className="muted">Final evaluation of the <b>last</b> checkpoint (primary, unselected). Per-seed value = mean over that seed's final evaluation episodes; bars show the mean across seeds, error bars the standard deviation across seeds (hidden when only one seed). Periodic evaluation during training is on the Environment analysis tab.</p>
      {envs.map((e) => {
        const rows = summaryFor(res, e);
        if (!rows.length) return <div key={e} className="card"><h2 className="h2">{envLabel(e)}</h2><p className="muted">No completed runs yet.</p></div>;
        const mk = (f: (r: ResultRow) => { mean?: number; std?: number }) => rows.map((r) => ({ name: algoName(r.algo), algo: r.algo, ...f(r) }));
        return (
          <div key={e}><h2 className="h2">{envLabel(e)}</h2>
            <div className="grid md:grid-cols-3 gap-3">
              <ErrBars title="Final mean reward" data={mk((r) => ({ mean: num(r.return_mean), std: num(r.return_std) }))} />
              <ErrBars title="Final success rate" pctAxis data={mk((r) => ({ mean: num(r.success_mean), std: num(r.success_std) }))} />
              <ErrBars title="Training runtime (s)" data={mk((r) => ({ mean: num(r.runtime_train_s_mean) }))} unit=" s" />
            </div>
            <table className="w-full text-sm mt-2 card !p-2"><thead><tr className="text-left text-xs text-slate-500"><th>Algorithm</th><th>Seeds</th><th>Mean reward ± std</th><th>95% CI</th><th>Success</th><th>Runtime (train)</th><th>Parameters</th><th /></tr></thead>
              <tbody>{rows.map((r) => <tr key={r.algo} className="border-t border-slate-100"><td className="py-1">{algoName(r.algo)}</td><td className="tabular-nums">{r.n_seeds}</td>
                <td className="tabular-nums">{fmt(num(r.return_mean) ?? null, 2)} ± {fmt(num(r.return_std) ?? null, 2)}</td><td className="tabular-nums">[{fmt(num(r.return_ci_low) ?? null, 1)}, {fmt(num(r.return_ci_high) ?? null, 1)}]</td>
                <td className="tabular-nums">{fmtPct(num(r.success_mean) ?? null)}</td><td className="tabular-nums">{fmtDur(num(r.runtime_train_s_mean) ?? null)}</td><td className="tabular-nums">{fmtInt(num(r.n_parameters) ?? null)}</td>
                <td><SeedCaution n={r.n_seeds} /></td></tr>)}</tbody></table>
          </div>);
      })}
      <div className="card"><h2 className="h2">Best and worst seed (final mean reward, last checkpoint)</h2>
        <table className="w-full text-sm"><thead><tr className="text-left text-xs text-slate-500"><th>Environment</th><th>Algorithm</th><th>n</th><th>Best seed</th><th>Worst seed</th></tr></thead>
          <tbody>{seedSpread.map((s) => <tr key={`${s.env}${s.algo}`} className="border-t border-slate-100"><td className="py-1">{envLabel(s.env)}</td><td>{algoName(s.algo)}</td><td>{s.n}</td>
            <td className="tabular-nums">seed {s.best?.seed}: {fmt(s.best?.finalMean ?? null, 1)}</td><td className="tabular-nums">seed {s.worst?.seed}: {fmt(s.worst?.finalMean ?? null, 1)}</td></tr>)}</tbody></table></div>
    </div>
  );
}

function EnvAnalysis({ kind, name, envs, res }: { kind: string; name: string; envs: string[]; res: Results | undefined }) {
  const [env, setEnv] = useState(envs[0] ?? 'cartpole');
  const [seedLines, setSeedLines] = useState(false);
  const cv = useCurves(kind, name, env);
  const data = useMemo(() => {
    const items = cv.data?.items ?? [];
    const steps = [...new Set(items.flatMap((i) => [...i.mean.map((p) => p.step), ...(seedLines ? Object.values(i.perSeed).flatMap((s) => s.map((p) => p.step)) : [])]))].sort((a, b) => a - b);
    return steps.map((st) => {
      const row: Record<string, number | undefined> = { step: st };
      items.forEach((i) => {
        row[i.label] = i.mean.find((p) => p.step === st)?.mean;
        if (seedLines) Object.entries(i.perSeed).forEach(([sd, pts]) => { row[`${i.label}#${sd}`] = pts.find((p) => p.step === st)?.mean; });
      });
      return row;
    });
  }, [cv.data, seedLines]);
  const items = cv.data?.items ?? [];
  const rows = res ? summaryFor(res, env) : [];
  return (
    <div className="space-y-3">
      <div className="flex gap-2 items-center flex-wrap">{envs.map((e) => <button key={e} className={`btn ${e === env ? 'btn-primary' : ''}`} onClick={() => setEnv(e)}>{envLabel(e)}</button>)}
        <label className="text-sm flex items-center gap-1 ml-auto"><input type="checkbox" checked={seedLines} onChange={(e) => setSeedLines(e.target.checked)} /> show individual seeds</label></div>
      <div className="card"><div className="text-xs font-semibold text-slate-600 mb-1">Periodic evaluation mean reward vs training step (mean across seeds, per algorithm)</div>
        {items.length === 0 ? <p className="muted py-6 text-center">No evaluation data for this environment yet.</p> : (
          <div style={{ height: 300 }}><ResponsiveContainer><LineChart data={data} margin={{ top: 4, right: 12, left: 0, bottom: 0 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="step" tick={{ fontSize: 10 }} /><YAxis tick={{ fontSize: 10 }} width={48} domain={['auto', 'auto']} /><Tooltip /><Legend />
            {items.map((i) => <Line key={i.label} type="monotone" dataKey={i.label} name={`${algoName(i.label)} (n=${i.seeds.length})`} stroke={algoColor(i.label)} strokeWidth={2.2} dot={false} connectNulls isAnimationActive={false} />)}
            {seedLines && items.flatMap((i) => Object.keys(i.perSeed).map((sd) => <Line key={`${i.label}#${sd}`} type="monotone" dataKey={`${i.label}#${sd}`} name={`${algoName(i.label)} seed ${sd}`} stroke={algoColor(i.label)} strokeOpacity={0.35} strokeWidth={1} dot={false} connectNulls legendType="none" isAnimationActive={false} />)) }
          </LineChart></ResponsiveContainer></div>)}
        <p className="muted mt-1">{cv.data?.note ?? ''} Periodic evaluation during training only: these are NOT the final results (see the final-results table below and the Algorithm comparison tab).</p></div>
      {rows.length > 0 && <div className="card"><h2 className="h2">Final results on {envLabel(env)} (last checkpoint)</h2>
        <table className="w-full text-sm"><thead><tr className="text-left text-xs text-slate-500"><th>Algorithm</th><th>Seeds</th><th>Mean reward ± std</th><th>Success</th><th>Steps to 90% of plateau</th><th>Final-window std</th></tr></thead>
          <tbody>{rows.map((r) => <tr key={r.algo} className="border-t border-slate-100"><td className="py-1">{algoName(r.algo)}</td><td>{r.n_seeds}</td><td className="tabular-nums">{fmt(num(r.return_mean) ?? null)} ± {fmt(num(r.return_std) ?? null)}</td><td>{fmtPct(num(r.success_mean) ?? null)}</td><td className="tabular-nums">{fmtInt(num(r.steps_to_90pct_plateau) ?? null)}</td><td className="tabular-nums">{fmt(num(r.final_window_std) ?? null)}</td></tr>)}</tbody></table></div>}
    </div>
  );
}

function History({ m, res }: { m: Matrix; res: Results | undefined }) {
  const [only, setOnly] = useState<'' | RunStatus>('');
  const [sort, setSort] = useState<'plan' | 'status'>('plan');
  const resByKey = useMemo(() => new Map((res?.runs ?? []).map((r) => [`${r.env}|${r.algo}|${r.seed}`, r])), [res]);
  const cells = m.cells.filter((c) => !only || c.status === only).sort((a, b) => (sort === 'status' ? STATUS_ORDER.indexOf(a.status) - STATUS_ORDER.indexOf(b.status) : 0));
  return (
    <div className="space-y-3">
      <div className="card"><div className="flex items-center gap-3 mb-2 flex-wrap"><h2 className="h2 !mb-0">All {m.total} planned experiments</h2>
        <select className="input !w-auto" value={only} onChange={(e) => setOnly(e.target.value as '' | RunStatus)}><option value="">all statuses</option>{STATUS_ORDER.map((s) => <option key={s} value={s}>{s} ({m.counts[s]})</option>)}</select>
        <select className="input !w-auto" value={sort} onChange={(e) => setSort(e.target.value as 'plan' | 'status')}><option value="plan">plan order</option><option value="status">by status</option></select></div>
        <div className="overflow-auto max-h-[65vh]"><table className="w-full text-sm"><thead className="sticky top-0 bg-white"><tr className="text-left text-xs text-slate-500"><th>#</th><th>Environment</th><th>Algorithm</th><th>Seed</th><th>Status</th><th>Step</th><th>Runtime</th><th title="last / best / latest_model">Checkpoints</th><th>Final mean (last)</th><th>Final success</th><th>Best-ckpt mean (biased)</th><th /></tr></thead>
          <tbody>{cells.map((c, i) => { const r = resByKey.get(`${c.env}|${c.label}|${c.seed}`); const ck = c.checkpoints;
            return <tr key={`${c.env}${c.label}${c.seed}`} className="border-t border-slate-100"><td className="text-slate-400">{i + 1}</td><td>{envLabel(c.env)}</td><td>{algoName(c.label)}</td><td className="tabular-nums">{c.seed}</td>
              <td><StatusBadge status={c.status} title={c.statusNote} /></td><td className="tabular-nums text-xs">{c.step === null ? '—' : `${fmtInt(c.step)} / ${fmtInt(c.plannedSteps)}`}</td><td className="tabular-nums">{fmtDur(c.runtimeS ?? c.elapsedS)}</td>
              <td className="text-xs">{ck ? `${ck['last.pt'] ? 'L' : '·'} ${ck['best.pt'] ? 'B' : '·'} ${ck['latest_model.pt'] ? 'S' : '·'}` : '—'}</td>
              <td className="tabular-nums">{fmt(r?.finalMean ?? null)}</td><td className="tabular-nums">{fmtPct(r?.finalSuccess ?? null)}</td><td className="tabular-nums text-slate-500">{fmt(r?.bestCheckpointMean ?? null)}</td>
              <td>{c.runId ? <Link className="text-indigo-600 text-xs" to={`/monitor?run=${encodeURIComponent(c.runId)}`}>details</Link> : ''}</td></tr>; })}</tbody></table></div>
        <p className="muted mt-2">Checkpoints: L = last.pt (resume), B = best.pt (model-only, selected on evaluation), S = latest_model.pt (snapshot). “—” means no value exists; it is never treated as zero. “Best-ckpt mean” is optimistically biased and is not a final result.</p></div>
      {res && res.excluded.length > 0 && <div className="card"><h2 className="h2">Runs excluded from the results (not counted, not zero)</h2>
        <ul className="text-sm space-y-1">{res.excluded.map((x) => <li key={x.runDir}><code className="text-xs">{x.runDir}</code>: {x.reason}</li>)}</ul></div>}
    </div>
  );
}

export default function Benchmark() {
  const [sp, setSp] = useSearchParams();
  const plans = usePlans();
  const planId = sp.get('plan') ?? (plans.data?.items.find((p) => p.id === 'formal') ? 'formal' : plans.data?.items[0]?.id ?? null);
  const tab = (TABS.includes(sp.get('tab') as Tab) ? sp.get('tab') : 'overview') as Tab;
  const plan = plans.data?.items.find((p) => p.id === planId);
  const matrix = useMatrix(planId);
  const results = useResults(plan?.kind, plan?.name);
  const set = (k: string, v: string) => { const n = new URLSearchParams(sp); n.set(k, v); setSp(n, { replace: true }); };
  const envs = useMemo(() => [...new Set((matrix.data?.cells ?? []).map((c) => c.env))], [matrix.data]);

  return (
    <div>
      <PageHeader title="Benchmark & Results" source="recorded"
        sub="Status and results of the planned experiment matrices (pilot and formal), read from the run files in outputs/. Formal and pilot are shown separately and never mixed."
        right={<div className="flex gap-2 items-center flex-wrap">{plans.data?.items.map((p) => <button key={p.id} className={`btn ${p.id === planId ? 'btn-primary' : ''}`} onClick={() => set('plan', p.id)}>{p.kind === 'formal' ? 'Formal' : 'Pilot'}: {p.name} ({p.nRuns})</button>)}<Link className="btn" to="/monitor">Live Monitor →</Link></div>} />
      {plans.isError && <div className="card text-red-700">Cannot reach the dashboard server: {(plans.error as Error).message}</div>}
      {plan && <Banner kind={plan.kind} name={plan.name} />}
      <div className="flex gap-1 mb-3 flex-wrap" role="tablist">{TABS.map((t) => <button key={t} role="tab" aria-selected={t === tab} className={`btn ${t === tab ? 'btn-primary' : ''}`} onClick={() => set('tab', t)}>{TAB_LABEL[t]}</button>)}</div>
      {matrix.isLoading && <div className="muted p-4" role="status">Loading…</div>}
      {matrix.isError && <div className="card text-red-700">{(matrix.error as Error).message}</div>}
      {matrix.data && plan && (
        <>
          {matrix.data.counts.completed === 0 && matrix.data.counts.running === 0 && <div className="rounded border border-slate-300 bg-white text-sm px-3 py-2 mb-3">No run of this experiment has started yet ({matrix.data.counts.queued} queued). Nothing is shown as a result until a run completes.</div>}
          {tab === 'overview' && <Overview m={matrix.data} />}
          {tab === 'matrix' && <MatrixView m={matrix.data} />}
          {tab === 'algorithms' && (results.data ? <Algorithms res={results.data} envs={envs} /> : <div className="card muted">{results.isError ? (results.error as Error).message : 'Loading results…'}</div>)}
          {tab === 'environments' && <EnvAnalysis kind={plan.kind} name={plan.name} envs={envs} res={results.data} />}
          {tab === 'history' && <History m={matrix.data} res={results.data} />}
        </>
      )}
    </div>
  );
}
