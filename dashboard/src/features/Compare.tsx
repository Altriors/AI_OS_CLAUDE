import { useMemo, useState } from 'react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Legend, Area, ComposedChart } from 'recharts';
import { useQ } from '../api';
import { useApp } from '../store';
import type { AlgoId, CompareRun } from '../api/types';
import { ALGO_IDS, ENVIRONMENTS, algoColor, algoName } from '../config/registry';
import { AlgoTag, Async, DataSourceBadge, Empty, Field, PageHeader, SeedCaution } from '../components/ui';
import { auc, download, fmt, fmtBytes, mean, std, toCSV } from '../lib';

export default function Compare() {
  const { compareSel, setCompareSel, smoothing } = useApp();
  const env = compareSel.environment;
  const q = useQ(['compare', env], (a) => a.compare(env));
  const [algos, setAlgos] = useState<AlgoId[]>(ALGO_IDS);
  const [seedFilter, setSeedFilter] = useState<number[]>([]);
  const [threshold, setThreshold] = useState(100);
  const [showIndiv, setShowIndiv] = useState(false);
  const [sortKey, setSortKey] = useState('algorithm');

  return (
    <div>
      <PageHeader title="Algorithm Comparison" sub="Learning curves and evaluation results from recorded runs. No winner is declared; interpret the numbers together with the seed counts." />
      <div className="card mb-4 flex flex-wrap gap-4 items-end">
        <Field label="Environment"><select className="input" value={env} onChange={(e) => setCompareSel({ environment: e.target.value, runIds: [] })}>{ENVIRONMENTS.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}</select></Field>
        <div><span className="label">Algorithms</span><div className="flex gap-3">{ALGO_IDS.map((a) => <label key={a} className="text-sm flex gap-1"><input type="checkbox" checked={algos.includes(a)} onChange={(e) => setAlgos(e.target.checked ? [...algos, a] : algos.filter((x) => x !== a))} />{algoName(a)}</label>)}</div></div>
        <Field label="Reward threshold"><input className="input w-28" type="number" value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} /></Field>
        <label className="text-sm flex gap-1 pb-2"><input type="checkbox" checked={showIndiv} onChange={(e) => setShowIndiv(e.target.checked)} />Show individual runs</label>
      </div>
      <Async q={q} isEmpty={(d) => !d.items.length} empty={<Empty title="No recorded runs for this environment">The backend returned no runs. Run experiments (or enable Demo Data) to populate this page.</Empty>}>
        {(d) => {
          const preset = compareSel.runIds;
          let runs = d.items.filter((r) => algos.includes(r.algorithm) && (!preset.length || preset.includes(r.runId)));
          const allSeeds = [...new Set(d.items.map((r) => r.seed))].sort((a, b) => a - b);
          if (seedFilter.length) runs = runs.filter((r) => seedFilter.includes(r.seed));
          return <Body runs={runs} allSeeds={allSeeds} seedFilter={seedFilter} setSeedFilter={setSeedFilter} threshold={threshold} showIndiv={showIndiv} smoothing={smoothing} sortKey={sortKey} setSortKey={setSortKey} env={env} source={d.source} preset={preset} clearPreset={() => setCompareSel({ runIds: [] })} />;
        }}
      </Async>
    </div>
  );
}

function Body({ runs, allSeeds, seedFilter, setSeedFilter, threshold, showIndiv, smoothing, sortKey, setSortKey, env, source, preset, clearPreset }: {
  runs: CompareRun[]; allSeeds: number[]; seedFilter: number[]; setSeedFilter: (s: number[]) => void; threshold: number; showIndiv: boolean; smoothing: number; sortKey: string; setSortKey: (k: string) => void; env: string; source: CompareRun['source']; preset: string[]; clearPreset: () => void;
}) {
  const algoList = [...new Set(runs.map((r) => r.algorithm))];
  const rows = useMemo(() => algoList.map((a) => {
    const rs = runs.filter((r) => r.algorithm === a);
    const finals = rs.map((r) => r.finalEval).filter((x): x is number => x !== undefined);
    const hits = rs.map((r) => r.curve.find((c) => c.reward >= threshold)?.step).filter((x): x is number => x !== undefined);
    const t = rs.map((r) => r.trainTimeSec).filter((x): x is number => x !== undefined);
    return {
      algorithm: a, seeds: rs.length, seed_list: rs.map((r) => r.seed).join(' '), eval_episodes: rs.map((r) => r.evalEpisodes).join('/'),
      final_eval_mean: mean(finals), final_eval_std: std(finals), best_reward: Math.max(...rs.map((r) => r.best ?? -Infinity)),
      steps_to_threshold: hits.length ? mean(hits) : NaN, reached: `${hits.length}/${rs.length}`, auc: mean(rs.map((r) => auc(r.curve))), train_time_s: mean(t),
    };
  }).sort((x, y) => (sortKey === 'algorithm' ? x.algorithm.localeCompare(y.algorithm) : ((y as never)[sortKey] as number) - ((x as never)[sortKey] as number))), [runs, threshold, sortKey, algoList]);

  // mean +- std band across seeds, on a shared step grid
  const grid = useMemo(() => [...new Set(runs.flatMap((r) => r.curve.map((c) => c.step)))].sort((a, b) => a - b), [runs]);
  const data = useMemo(() => {
    const w = Math.max(1, smoothing);
    return grid.map((step) => {
      const row: Record<string, number | number[]> = { step };
      for (const a of algoList) {
        const vs = runs.filter((r) => r.algorithm === a).map((r) => {
          const i = r.curve.findIndex((c) => c.step === step); if (i < 0) return NaN;
          const sl = r.curve.slice(Math.max(0, i - w + 1), i + 1); return mean(sl.map((c) => c.reward));
        }).filter((v) => !Number.isNaN(v));
        if (vs.length) { const m = mean(vs), s = vs.length > 1 ? std(vs) : 0; row[a] = m; row[`${a}_band`] = [m - s, m + s]; }
      }
      if (showIndiv) runs.forEach((r) => { const c = r.curve.find((x) => x.step === step); if (c) row[`run_${r.runId}`] = c.reward; });
      return row;
    });
  }, [grid, runs, algoList, smoothing, showIndiv]);

  const th = (k: string, l: string) => <th><button className="underline-offset-2 hover:underline" onClick={() => setSortKey(k)} aria-label={`Sort by ${l}`}>{l}{sortKey === k ? ' ▼' : ''}</button></th>;
  return (
    <div className="space-y-4">
      {preset.length > 0 && <div className="text-sm bg-sky-50 border border-sky-200 rounded px-3 py-1">Showing {preset.length} preselected run(s) from another page. <button className="underline" onClick={clearPreset}>Show all</button></div>}
      <div className="card">
        <div className="flex justify-between items-center mb-2 flex-wrap gap-2">
          <h2 className="h2 !mb-0">Learning curves — {env} <DataSourceBadge source={source} /></h2>
          <div className="flex gap-2 items-center"><span className="muted">Seeds:</span>{allSeeds.map((s) => <label key={s} className="text-sm flex gap-1"><input type="checkbox" checked={!seedFilter.length || seedFilter.includes(s)} onChange={(e) => { const cur = seedFilter.length ? seedFilter : allSeeds; setSeedFilter(e.target.checked ? [...cur, s] : cur.filter((x) => x !== s)); }} />{s}</label>)}</div>
        </div>
        <p className="muted mb-1">Line = mean across seeds; shaded band = ±1 std. Number of seeds per algorithm: {algoList.map((a) => `${algoName(a)}: ${runs.filter((r) => r.algorithm === a).length}`).join(' · ')}</p>
        <div className="h-80" id="curve-chart">
          <ResponsiveContainer>
            <ComposedChart data={data}>
              <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="step" type="number" domain={['dataMin', 'dataMax']} tick={{ fontSize: 11 }} /><YAxis tick={{ fontSize: 11 }} width={50} /><Tooltip /><Legend />
              {algoList.map((a) => <Area key={a + 'b'} dataKey={`${a}_band`} stroke="none" fill={algoColor(a)} fillOpacity={0.15} isAnimationActive={false} legendType="none" />)}
              {algoList.map((a) => <Line key={a} dataKey={a} name={algoName(a)} stroke={algoColor(a)} dot={false} strokeWidth={2.2} isAnimationActive={false} />)}
              {showIndiv && runs.map((r) => <Line key={r.runId} dataKey={`run_${r.runId}`} name={r.runId} stroke={algoColor(r.algorithm)} strokeOpacity={0.35} dot={false} strokeWidth={1} isAnimationActive={false} legendType="none" connectNulls />)}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <div className="mt-2 flex gap-2 secondary"><button className="btn" onClick={() => exportSvg()}>Export chart (SVG)</button></div>
      </div>

      <div className="card overflow-x-auto">
        <div className="flex justify-between items-center mb-2"><h2 className="h2 !mb-0">Summary table</h2><button className="btn" onClick={() => download(`comparison-${env}.csv`, toCSV(rows), 'text/csv')}>Export CSV</button></div>
        <table className="tbl">
          <thead><tr>{th('algorithm', 'Algorithm')}{th('seeds', 'Seeds (n)')}<th>Eval episodes</th>{th('final_eval_mean', 'Final eval mean')}<th>Std</th>{th('best_reward', 'Best reward')}{th('steps_to_threshold', `Steps to ≥${threshold}`)}<th>Reached</th>{th('auc', 'AUC')}{th('train_time_s', 'Train time (s)')}</tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.algorithm}><td><AlgoTag id={r.algorithm} /></td><td>{r.seeds} <SeedCaution n={r.seeds} /></td><td>{r.eval_episodes}</td><td>{fmt(r.final_eval_mean)}</td><td>{fmt(r.final_eval_std)}</td><td>{fmt(r.best_reward)}</td><td>{fmt(r.steps_to_threshold, 0)}</td><td>{r.reached}</td><td>{fmt(r.auc, 0)}</td><td>{fmt(r.train_time_s, 0)}</td></tr>
          ))}</tbody>
        </table>
        <p className="muted mt-2">AUC = trapezoidal area under the recorded learning curve. Std is the sample standard deviation across seeds (undefined for n=1). Missing values are shown as “—”, never estimated.</p>
      </div>

      <div className="card overflow-x-auto">
        <div className="flex justify-between items-center mb-2"><h2 className="h2 !mb-0">Individual seed results</h2>
          <button className="btn" onClick={() => download(`runs-${env}.csv`, toCSV(runs.map((r) => ({ run: r.runId, algorithm: r.algorithm, seed: r.seed, final_eval: r.finalEval, best: r.best, eval_episodes: r.evalEpisodes, train_time_s: r.trainTimeSec }))), 'text/csv')}>Export CSV</button></div>
        <table className="tbl"><thead><tr><th>Run</th><th>Algorithm</th><th>Seed</th><th>Final eval</th><th>Best</th><th>Eval episodes</th><th>Source</th></tr></thead>
          <tbody>{runs.map((r) => <tr key={r.runId}><td>{r.runId}</td><td><AlgoTag id={r.algorithm} /></td><td>{r.seed}</td><td>{fmt(r.finalEval)}</td><td>{fmt(r.best)}</td><td>{r.evalEpisodes}</td><td><DataSourceBadge source={r.source} /></td></tr>)}</tbody></table>
      </div>

      <div className="card overflow-x-auto">
        <h2 className="h2">Model statistics</h2>
        <table className="tbl"><thead><tr><th>Algorithm</th><th>Classical params</th><th>Quantum params</th><th>Model size</th><th>Inference latency (ms)</th><th>Train ms/step</th><th>Memory (MB)</th></tr></thead>
          <tbody>{algoList.map((a) => {
            const s = runs.filter((r) => r.algorithm === a && r.stats).map((r) => r.stats!);
            const m = (k: keyof NonNullable<CompareRun['stats']>) => { const v = s.map((x) => x[k]).filter((x): x is number => typeof x === 'number'); return v.length ? mean(v) : undefined; };
            return <tr key={a}><td><AlgoTag id={a} /></td><td>{fmt(m('classicalParams'), 0)}</td><td>{fmt(m('quantumParams'), 0)}</td><td>{fmtBytes(m('sizeBytes'))}</td><td>{fmt(m('inferenceMs'))}</td><td>{fmt(m('trainMsPerStep'))}</td><td>{fmt(m('memoryMB'), 0)}</td></tr>;
          })}</tbody></table>
        <p className="muted mt-2">Means over available runs; “—” = not reported by backend.</p>
      </div>
    </div>
  );
}

function exportSvg() {
  const svg = document.querySelector('#curve-chart svg');
  if (svg) download('learning-curves.svg', new XMLSerializer().serializeToString(svg), 'image/svg+xml');
}

void LineChart;
