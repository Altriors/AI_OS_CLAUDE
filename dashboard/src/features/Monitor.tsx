import { useEffect, useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { envLabel, fmt, fmtDur, fmtInt, fmtPct, STATUS_ORDER, useMonitorStream, type RunDetail, type RunStatus, type RunSummary } from '../api/monitor';
import { MiniChart } from '../components/charts';
import { ConnPill, KindBadge, ProgressBar, StatusBadge } from '../components/monitorUi';
import { PageHeader, Stat } from '../components/ui';
import { algoColor, algoName } from '../config/registry';

const MA_WINDOW = 20;

function movingAverage(vals: (number | null)[], w: number): (number | undefined)[] {
  const out: (number | undefined)[] = [];
  for (let i = 0; i < vals.length; i++) {
    const win = vals.slice(Math.max(0, i - w + 1), i + 1).filter((v): v is number => v !== null);
    out.push(win.length ? win.reduce((a, b) => a + b, 0) / win.length : undefined);
  }
  return out;
}
const u = (v: number | null | undefined) => (v === null || v === undefined ? undefined : v);

function RunRow({ r, selected, onPick }: { r: RunSummary; selected: boolean; onPick: () => void }) {
  return (
    <tr onClick={onPick} className={`cursor-pointer border-t border-slate-100 hover:bg-slate-50 ${selected ? 'bg-indigo-50' : ''}`} aria-selected={selected}>
      <td className="py-1.5 pl-2"><StatusBadge status={r.status} title={r.statusNote} /></td>
      <td><KindBadge kind={r.kind} /></td>
      <td><span className="inline-flex items-center gap-1 text-sm"><span className="w-2.5 h-2.5 rounded-sm" style={{ background: algoColor(r.arm ?? r.algo ?? '') }} />{algoName(r.arm ?? r.algo ?? '—')}</span></td>
      <td className="text-sm">{envLabel(r.env)}</td>
      <td className="tabular-nums text-sm">{r.seed ?? '—'}</td>
      <td className="w-32 pr-2"><ProgressBar pct={r.pct} status={r.status} /><div className="text-[10px] text-slate-500 tabular-nums">{fmtInt(r.step)} / {fmtInt(r.totalSteps)}</div></td>
    </tr>
  );
}

function Charts({ d }: { d: RunDetail }) {
  const evalData = useMemo(() => d.series.eval.map((p) => ({ step: u(p.step), mean: u(p.mean), success: u(p.success) })).filter((p) => p.step !== undefined) as Record<string, number | undefined>[], [d]);
  const trainData = useMemo(() => d.series.train.map((p) => ({ step: u(p.step), loss: u(p.loss), epsilon: u(p.epsilon), meanQ: u(p.meanQ) })).filter((p) => p.step !== undefined) as Record<string, number | undefined>[], [d]);
  const epData = useMemo(() => {
    const ma = movingAverage(d.series.episodes.map((p) => p.return), MA_WINDOW);
    return d.series.episodes.map((p, i) => ({ step: u(p.step), reward: u(p.return), avg: ma[i] })).filter((p) => p.step !== undefined) as Record<string, number | undefined>[];
  }, [d]);
  return (
    <div className="grid md:grid-cols-2 gap-3">
      <MiniChart title="Evaluation mean reward vs training step (periodic evaluation, fixed seeds)" data={evalData} keys={[{ key: 'mean', color: '#4f46e5', name: 'eval mean reward' }]} height={190} />
      <MiniChart title={`Training-episode reward vs step (exploratory policy; avg = last ${MA_WINDOW} episodes)`} data={epData} keys={[{ key: 'reward', color: '#cbd5e1', name: 'episode reward' }, { key: 'avg', color: '#0f766e', name: `moving avg (${MA_WINDOW})` }]} height={190} />
      <MiniChart title="Training loss vs step (mean over each logging window)" data={trainData} keys={[{ key: 'loss', color: '#dc2626', name: 'loss' }]} height={170} />
      <MiniChart title="Evaluation success rate vs step" data={evalData} keys={[{ key: 'success', color: '#16a34a', name: 'success rate' }]} height={170} />
      <MiniChart title="Exploration epsilon vs step" data={trainData} keys={[{ key: 'epsilon', color: '#d97706', name: 'epsilon' }]} height={170} />
      <MiniChart title="Mean max-Q vs step (learner statistic, where logged)" data={trainData} keys={[{ key: 'meanQ', color: '#7c3aed', name: 'mean Q' }]} height={170} />
    </div>
  );
}

function Detail({ d }: { d: RunDetail }) {
  const r = d.run;
  const latest = [...d.checkpoints].sort((a, b) => b.modified.localeCompare(a.modified))[0];
  const stale = r.status === 'running' && r.progressAgeS !== null && r.progressAgeS > 600;
  return (
    <div className="space-y-3">
      <div className="card">
        <div className="flex items-center gap-2 flex-wrap">
          <StatusBadge status={r.status} title={r.statusNote} /><KindBadge kind={r.kind} />
          <span className="font-semibold">{algoName(r.arm ?? r.algo ?? '—')}</span><span className="text-slate-500">on</span>
          <span className="font-semibold">{envLabel(r.env)}</span><span className="text-slate-500">· seed</span><span className="font-semibold tabular-nums">{r.seed ?? '—'}</span>
        </div>
        <div className="muted mt-1 break-all">Run ID: <code className="text-xs">{r.id}</code> · experiment <code className="text-xs">{r.experiment ?? '—'}</code> · config hash <code className="text-xs">{r.configHash?.slice(0, 12) ?? '—'}</code></div>
        {r.statusNote && <div className={`mt-2 text-sm rounded border px-2 py-1 ${r.status === 'interrupted' ? 'bg-amber-50 border-amber-300 text-amber-900' : r.status === 'failed' ? 'bg-red-50 border-red-300 text-red-800' : 'bg-slate-50 border-slate-200 text-slate-700'}`}>{r.statusNote}</div>}
        {r.status === 'interrupted' && <div className="mt-2 text-sm text-slate-700">{r.resumable ? 'A resumable checkpoint exists. Re-run the SAME command you started it with and add ' : 'No full checkpoint was saved yet; restarting begins from scratch. To continue use '}<code className="text-xs">--resume</code> (and <code className="text-xs">--break-lock</code> if the process was killed). The dashboard never resumes or modifies runs.</div>}
        {stale && <div className="mt-2 text-sm bg-amber-50 border border-amber-300 text-amber-900 rounded px-2 py-1">progress.json has not changed for {fmtDur(r.progressAgeS)}: this can be normal for slow algorithms (HQDQN) between logging intervals.</div>}
        <div className="mt-3"><ProgressBar pct={r.pct} status={r.status} /></div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-2">
        <Stat label="Training step" value={`${fmtInt(r.step)}`} sub={`of ${fmtInt(r.totalSteps)}`} />
        <Stat label="Progress" value={r.pct === null ? '—' : `${r.pct.toFixed(1)}%`} />
        <Stat label="Training episodes" value={fmtInt(r.episodes)} />
        <Stat label="Last TRAINING episode reward" value={fmt(r.lastTrainReturn, 1)} sub="exploratory policy" />
        <Stat label="Last EVALUATION mean reward" value={fmt(r.lastEvalMean, 1)} sub={r.lastEvalStep === null ? 'no evaluation yet' : `at step ${fmtInt(r.lastEvalStep)}`} />
        <Stat label="Evaluation success rate" value={fmtPct(r.lastEvalSuccess)} />
        <Stat label="Training loss" value={r.loss === null ? '—' : r.loss.toPrecision(3)} sub={r.loss === null ? 'not provided yet' : undefined} />
        <Stat label="Epsilon" value={fmt(r.epsilon, 3)} sub={r.algo === 'rainbow' && (r.epsilon ?? 0) === 0 ? 'NoisyNet-only Rainbow (original configuration, historical)' : undefined} />
        <Stat label="Learning rate" value={d.config.learningRate === null ? '—' : d.config.learningRate.toString()} sub="configured constant" />
        <Stat label={r.status === 'completed' ? 'Total runtime' : 'Elapsed training time'} value={fmtDur(r.elapsedS)} sub={r.status === 'running' && r.progressAgeS !== null ? `as of ${fmtDur(r.progressAgeS)} ago` : undefined} />
        <Stat label="Latest checkpoint" value={latest ? latest.name : '—'} sub={latest ? `${latest.modified.replace('T', ' ')} · ${(latest.sizeBytes / 1e6).toFixed(1)} MB` : 'none saved yet'} />
        <Stat label="Parameters" value={fmtInt(d.manifest.nParameters)} />
      </div>

      <Charts d={d} />
      <p className="muted">Curves read directly from <code>eval.csv</code>, <code>train_log.csv</code> and <code>episodes.csv</code>. Training rewards come from the exploratory policy and are NOT comparable with evaluation rewards (greedy policy on fixed evaluation seeds). Values the trainer has not produced are shown as "—" or left as gaps, never as zero. Long series are thinned for display.</p>

      {d.finalEval && (
        <div className="card">
          <h2 className="h2">Final evaluation (after training)</h2>
          <div className="grid md:grid-cols-2 gap-2">
            <Stat label="LAST checkpoint (primary result)" value={fmt(d.finalEval.last?.meanReturn, 2)} sub={`± ${fmt(d.finalEval.last?.stdReturn, 2)} over ${d.finalEval.last?.episodes ?? '—'} episodes · success ${fmtPct(d.finalEval.last?.successRate)}`} />
            <Stat label="BEST checkpoint (selected on evaluation: biased, not a final result)" value={fmt(d.finalEval.best?.meanReturn, 2)} sub={`success ${fmtPct(d.finalEval.best?.successRate)}`} />
          </div>
          <p className="muted mt-2">{d.finalEval.note}. This is the final evaluation, kept separate from the periodic evaluation curve above.</p>
        </div>
      )}

      <div className="card">
        <h2 className="h2">Checkpoints</h2>
        {d.checkpoints.length === 0 ? <p className="muted">No checkpoint files yet (the first one is written at step {fmtInt(d.config.checkpointInterval)}).</p> : (
          <table className="w-full text-sm"><thead><tr className="text-left text-xs text-slate-500"><th>File</th><th>Role</th><th>Size</th><th>Last written</th></tr></thead>
            <tbody>{d.checkpoints.map((c) => <tr key={c.name} className="border-t border-slate-100"><td className="py-1"><code>{c.name}</code></td><td>{c.role}</td><td className="tabular-nums">{(c.sizeBytes / 1e6).toFixed(2)} MB</td><td className="tabular-nums">{c.modified.replace('T', ' ')}</td></tr>)}</tbody></table>
        )}
        <p className="muted mt-1">Each checkpoint file is overwritten as training proceeds, so only the latest version of each exists; a step-by-step checkpoint history is not kept by the trainer.{d.manifest.resumeSteps && d.manifest.resumeSteps.length ? ` This run was resumed at step(s) ${d.manifest.resumeSteps.join(', ')}.` : ''}</p>
        {d.integrity && <p className="mt-1 text-sm">{d.integrity.verified ? <span className="text-emerald-700">Integrity check: recorded file hashes match.</span> : <span className="text-red-700">Integrity check FAILED: {d.integrity.problems.join('; ')}</span>}</p>}
      </div>
    </div>
  );
}

export default function Monitor() {
  const [sp, setSp] = useSearchParams();
  const runParam = sp.get('run');
  const kind = sp.get('kind') ?? '';
  const [status, setStatus] = useState<'' | RunStatus>('');
  const [follow, setFollow] = useState(!runParam);
  const [selected, setSelected] = useState<string | null>(runParam);
  const { runs, detail, conn, lastUpdate } = useMonitorStream(selected, kind || undefined, undefined);

  // follow mode: show whichever experiment is currently running (the matrix runs one after another)
  useEffect(() => {
    if (!follow) return;
    const running = runs.find((r) => r.status === 'running');
    if (running && running.id !== selected) setSelected(running.id);
  }, [runs, follow, selected]);
  useEffect(() => {
    const next = new URLSearchParams(sp);
    if (selected) next.set('run', selected); else next.delete('run');
    if (next.toString() !== sp.toString()) setSp(next, { replace: true });
  }, [selected]); // eslint-disable-line react-hooks/exhaustive-deps

  const shown = useMemo(() => [...runs].filter((r) => !status || r.status === status).sort((a, b) =>
    STATUS_ORDER.indexOf(a.status) - STATUS_ORDER.indexOf(b.status) || (a.kind ?? '').localeCompare(b.kind ?? '') || (a.env ?? '').localeCompare(b.env ?? '') || (a.algo ?? '').localeCompare(b.algo ?? '') || (a.seed ?? 0) - (b.seed ?? 0)), [runs, status]);
  const counts = useMemo(() => Object.fromEntries(STATUS_ORDER.map((s) => [s, runs.filter((r) => r.status === s).length])) as Record<RunStatus, number>, [runs]);
  const selSummary = runs.find((r) => r.id === selected);

  return (
    <div>
      <PageHeader title="Live Monitor" source="live"
        sub="Watches runs started with the normal command line (run_experiments.py / train.py). Read-only: this page only reads the run files, so closing it never affects training."
        right={<div className="flex items-center gap-2 flex-wrap"><ConnPill conn={conn} />{lastUpdate && <span className="muted">updated {new Date(lastUpdate).toLocaleTimeString()}</span>}</div>} />

      <div className="card mb-3 flex items-center gap-3 flex-wrap">
        <label className="flex items-center gap-1 text-sm"><input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow the running experiment</label>
        <label className="text-sm flex items-center gap-1">Kind
          <select className="input !w-auto" value={kind} onChange={(e) => { const n = new URLSearchParams(sp); if (e.target.value) n.set('kind', e.target.value); else n.delete('kind'); setSp(n, { replace: true }); }}>
            <option value="">all</option><option value="pilot">pilot</option><option value="formal">formal</option><option value="dev">dev</option>
          </select></label>
        <label className="text-sm flex items-center gap-1">Status
          <select className="input !w-auto" value={status} onChange={(e) => setStatus(e.target.value as '' | RunStatus)}>
            <option value="">all</option>{STATUS_ORDER.filter((s) => s !== 'queued').map((s) => <option key={s} value={s}>{s}</option>)}
          </select></label>
        <div className="flex gap-1 flex-wrap">{STATUS_ORDER.filter((s) => s !== 'queued').map((s) => <span key={s} className="text-xs"><StatusBadge status={s} /> {counts[s]}</span>)}</div>
        <Link className="btn ml-auto" to="/benchmark">Benchmark &amp; results →</Link>
      </div>

      <div className="grid lg:grid-cols-[minmax(0,26rem)_minmax(0,1fr)] gap-3 items-start">
        <div className="card !p-0 overflow-hidden">
          <div className="px-3 py-2 border-b border-slate-200 text-sm font-semibold">Runs found in outputs/ ({shown.length})</div>
          {conn === 'lost' && runs.length === 0 ? <p className="p-3 muted">Cannot reach the dashboard server. Start it with <code>python scripts/demo.py</code>.</p> :
            shown.length === 0 ? <p className="p-3 muted">No runs found yet. Start one in another terminal, e.g. <code>python scripts/run_experiments.py --spec configs/experiments/pilot.yaml</code>; it appears here within a few seconds. Runs that are planned but not started yet are listed on the Benchmark page as queued.</p> : (
              <div className="max-h-[70vh] overflow-auto"><table className="w-full">
                <thead className="sticky top-0 bg-white"><tr className="text-left text-xs text-slate-500"><th className="pl-2 py-1">Status</th><th>Kind</th><th>Algorithm</th><th>Env</th><th>Seed</th><th>Progress</th></tr></thead>
                <tbody>{shown.map((r) => <RunRow key={r.id} r={r} selected={r.id === selected} onPick={() => { setFollow(false); setSelected(r.id); }} />)}</tbody></table></div>)}
        </div>

        <div>
          {!selected ? <div className="card muted">Select a run on the left, or keep "Follow the running experiment" ticked to watch whichever run is training.</div> :
            !detail ? <div className="card muted" role="status">{selSummary ? 'Loading run details…' : 'This run was not found in the scanned output folders.'}</div> : <Detail d={detail} />}
        </div>
      </div>
    </div>
  );
}
