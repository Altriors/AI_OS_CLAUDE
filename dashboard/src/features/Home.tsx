import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { envLabel, monitorApi } from '../api/monitor';
import { fmt } from '../lib';

export default function Home() {
  const q = useQuery({ queryKey: ['pulse-runs'], queryFn: () => monitorApi.runs(), refetchInterval: 5000, retry: false });
  const runs = [...(q.data?.items ?? [])].sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt)));
  const run = runs.find((r) => r.status === 'running') ?? runs.find((r) => r.algo === 'hqdqn') ?? runs[0];
  const other = run && runs.find((r) => r.id !== run.id && r.kind === run.kind && r.experiment === run.experiment && r.env === run.env && r.seed === run.seed && r.algo === (run.algo === 'dqn' ? 'hqdqn' : 'dqn'));
  const d = useQuery({ queryKey: ['pulse-run', run?.id], queryFn: () => monitorApi.run(run!.id), enabled: !!run, refetchInterval: 5000, retry: false });
  const o = useQuery({ queryKey: ['pulse-run', other?.id], queryFn: () => monitorApi.run(other!.id), enabled: !!other, refetchInterval: 5000, retry: false });
  const steps = new Map<number, Record<string, number>>();
  for (const x of [d.data, o.data]) for (const p of x?.series.eval ?? []) if (p.step != null && p.mean != null) steps.set(p.step, { ...steps.get(p.step), step: p.step, [String(x!.run.algo)]: p.mean });
  const curve = [...steps.values()].sort((a, b) => a.step - b.step);
  const card = (t: string, v: string, s: string) => <div className="card"><div className="muted">{t}</div><div className="text-3xl font-bold">{v}</div><div className="text-xs text-teal-700">{s}</div></div>;
  const small = (t: string, data: object[], x: string, y: string) => (
    <div className="card"><h2 className="h2">{t}</h2>{data.length ? <ResponsiveContainer width="100%" height={160}><LineChart data={data}><CartesianGrid stroke="#eef2f7" /><XAxis dataKey={x} fontSize={11} /><YAxis fontSize={11} width={40} /><Tooltip /><Line dataKey={y} dot={false} stroke="#0d9488" isAnimationActive={false} /></LineChart></ResponsiveContainer> : <p className="muted">No data recorded.</p>}</div>
  );
  return (
    <div className="space-y-4">
      <div><h1 className="text-2xl font-bold">Pulse</h1><p className="muted">{run ? `${String(run.algo).toUpperCase()} on ${envLabel(run.env)}, seed ${run.seed}, ${run.kind}, ${run.status}` : q.isError ? 'Cannot reach the backend run monitor.' : q.isLoading ? 'Loading runs…' : 'No runs found in outputs/.'}</p></div>
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {card('Latest evaluation reward', fmt(run?.lastEvalMean ?? undefined), 'mean at last evaluation')}
        {card('Best evaluation reward', fmt(run?.bestEvalReturn ?? undefined), 'this run')}
        {card('Episodes', run?.episodes != null ? String(run.episodes) : '—', 'this run')}
        {card('Progress', run?.pct != null ? `${Math.round(run.pct)}%` : '—', 'of planned steps')}
      </div>
      <div className="grid lg:grid-cols-4 gap-4">
        <div className="lg:col-span-3 space-y-4">
          <div className="card"><h2 className="h2">Learning curve (evaluation reward against steps)</h2>
            {curve.length ? <ResponsiveContainer width="100%" height={300}><LineChart data={curve}><CartesianGrid stroke="#eef2f7" /><XAxis dataKey="step" type="number" domain={['dataMin', 'dataMax']} fontSize={11} /><YAxis fontSize={11} /><Tooltip /><Legend /><Line name="HQDQN" dataKey="hqdqn" stroke="#2563eb" strokeWidth={2.5} connectNulls /><Line name="DQN" dataKey="dqn" stroke="#0d9488" strokeWidth={2.5} connectNulls />{run && run.algo !== 'dqn' && run.algo !== 'hqdqn' && <Line dataKey={String(run.algo)} stroke="#7c3aed" />}</LineChart></ResponsiveContainer> : <p className="muted">No evaluations recorded yet.</p>}
          </div>
          <div className="grid md:grid-cols-2 gap-4">{small('Loss', d.data?.series.train ?? [], 'step', 'loss')}{small('Episode length', d.data?.series.episodes ?? [], 'episode', 'length')}</div>
        </div>
        <aside className="card space-y-3 text-sm self-start">
          <div><b>Step</b><div>{run?.step ?? '—'} of {run?.totalSteps ?? '—'}</div></div>
          <div><b>Epsilon</b><div>{fmt(run?.epsilon ?? undefined)}</div></div>
          <div><b>Last updated</b><div>{run?.updatedAt ? new Date(run.updatedAt).toLocaleString() : '—'}</div></div>
          <Link className="btn btn-primary block text-center" to="/watch">Watch the agent</Link>
          <Link className="btn block text-center" to="/quantum">Quantum Inspector</Link>
        </aside>
      </div>
    </div>
  );
}
