import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useApi, useQ } from '../api';
import { useApp } from '../store';
import type { AlgoId, StreamStatus, WatchStep } from '../api/types';
import { ALGO_IDS, ENVIRONMENTS, algoName, isHybridAlgo } from '../config/registry';
import { DataSourceBadge, Empty, ErrorBox, Field, PageHeader } from '../components/ui';
import { VectorBars } from '../components/charts';
import EnvView from '../components/EnvView';
import { fmt } from '../lib';
import { CircuitDiagram } from '../components/CircuitView';
import Recordings from '../components/Recordings';

interface Ep { episode: number; length: number; reward: number; end: string }

function Agent({ label, algorithm, environment, seed, modelId, greedy, speed, trigger }: {
  label: string; algorithm: AlgoId; environment: string; seed: number; modelId?: string; greedy: boolean; speed: number; trigger: { n: number; cmd: string };
}) {
  const api = useApi();
  const nav = useNavigate();
  const sendToQuantum = useApp((s) => s.sendToQuantum);
  const sid = useRef<string | null>(null);
  const unsub = useRef<(() => void) | null>(null);
  const [hist, setHist] = useState<WatchStep[]>([]);
  const [eps, setEps] = useState<Ep[]>([]);
  const [sel, setSel] = useState<number | null>(null);
  const [stream, setStream] = useState<StreamStatus>('idle');
  const [err, setErr] = useState<unknown>(null);
  const [rec, setRec] = useState(false);
  const circuit = useQ(['circuit', modelId], (a) => a.circuit(modelId as never), { enabled: !!modelId && isHybridAlgo(algorithm) });
  const [badge, setBadge] = useState<{ b?: string; l?: string }>({});
  const envDef = ENVIRONMENTS.find((e) => e.id === environment);

  const stop = () => { unsub.current?.(); unsub.current = null; };
  const ensure = async () => {
    if (sid.current) return sid.current;
    const r = await api.createWatch({ algorithm, environment, modelId, seed, greedy });
    sid.current = r.sessionId;
    setBadge({ b: r.modelBadge, l: r.modelLabel });
    unsub.current = api.subscribeWatch(r.sessionId, {
      onStatus: setStream,
      onMessage: (m) => {
        setHist((h) => [...h, m].slice(-400));
        if (m.terminated || m.truncated) setEps((e) => [...e, { episode: m.episode, length: m.step, reward: m.cumulativeReward, end: m.terminated ? 'terminated' : 'truncated' }]);
      },
    });
    return sid.current;
  };
  const run = async (cmd: string) => {
    try {
      setErr(null);
      const id = await ensure();
      if (cmd === 'reset') { setHist([]); setEps([]); setSel(null); }
      await api.watchControl(id, cmd as never, cmd === 'play' ? { speed } : {});
    } catch (e) { setErr(e); }
  };
  useEffect(() => { if (trigger.n > 0) void run(trigger.cmd); /* eslint-disable-next-line */ }, [trigger.n]);
  useEffect(() => () => { stop(); if (sid.current) void api.watchControl(sid.current, 'pause').catch(() => {}); }, []); // eslint-disable-line
  // settings changed => new session
  useEffect(() => { stop(); sid.current = null; setHist([]); setEps([]); setSel(null); setStream('idle'); }, [algorithm, environment, seed, modelId, greedy]);

  const last = hist[hist.length - 1];
  const withFrame = [...hist].reverse().find((h) => h.frame);
  const shown = sel !== null ? hist[sel] : last;
  const lost = stream === 'lost';
  return (
    <div className="card space-y-3">
      <div className="flex items-center justify-between flex-wrap gap-2">
        <div className="font-semibold">{label}: {algoName(algorithm)} <span className="muted">· {environment} · seed {seed}</span></div>
        <div className="flex gap-2 items-center">{last && <DataSourceBadge source={last.source} />}<span className="pill border-slate-300">stream: {stream}</span></div>
      </div>
      {!!err && <ErrorBox error={err} />}
      {(last?.modelBadge ?? badge.b) && ((last?.modelBadge ?? badge.b) === 'UNTRAINED'
        ? <div className="text-sm bg-amber-50 border border-amber-300 rounded px-2 py-1"><b>UNTRAINED</b>: random initial weights, shown only for contrast. This is not a trained result.</div>
        : <div className="text-sm"><span className="pill border-emerald-500 text-emerald-700">{last?.modelBadge ?? badge.b}</span> <span className="muted">{last?.modelLabel ?? badge.l}{last?.explored ? ' · last action was an exploration step' : ''}</span></div>)}
      <div className="grid gap-4 items-start" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 420px), 1fr))' }}>
      <div className="space-y-3">
      <EnvView env={environment} obs={shown?.observation} frame={sel === null ? withFrame?.frame : shown?.frame} lost={lost} />
      <div className="flex flex-wrap gap-2 secondary" role="group" aria-label={`${label} controls`}>
        {sid.current === null || true ? null : null}
        <button className="btn btn-primary" onClick={() => run('play')}>▶ Play</button>
        <button className="btn" onClick={() => run('pause')}>⏸ Pause</button>
        <button className="btn" onClick={() => run('step')}>⏭ Step</button>
        <button className="btn" onClick={() => run('reset')}>↺ Reset</button>
        <button className="btn" onClick={async () => { await run(rec ? 'record/stop' : 'record/start'); setRec(!rec); }}>{rec ? '■ Stop recording' : '● Record'}</button>
        {isHybridAlgo(algorithm) && shown && <button className="btn" onClick={() => { sendToQuantum(shown.observation, modelId); nav('/quantum'); }}>Send observation to Quantum Inspector →</button>}
      </div>
      {sel !== null && <div className="text-sm bg-sky-50 border border-sky-200 rounded px-2 py-1">Inspecting past step {hist[sel]?.step} (episode {hist[sel]?.episode}). <button className="underline" onClick={() => setSel(null)}>Return to live</button></div>}
      <div className="space-y-3 secondary">
        <div><div className="label">Episode history</div>
          {eps.length ? <table className="tbl"><thead><tr><th>Ep</th><th>Length</th><th>Reward</th><th>End</th></tr></thead><tbody>{eps.slice(-8).map((e) => <tr key={e.episode}><td>{e.episode}</td><td>{e.length}</td><td>{fmt(e.reward)}</td><td>{e.end}</td></tr>)}</tbody></table> : <div className="muted">No completed episodes.</div>}
        </div>
        <div><div className="label">Step log (click a row to inspect)</div>
          <div className="max-h-40 overflow-auto border border-slate-200 rounded">
            <table className="tbl"><tbody>{hist.slice(-60).map((h) => { const i = hist.indexOf(h); return <tr key={i} className={`cursor-pointer hover:bg-slate-50 ${sel === i ? 'bg-sky-50' : ''}`} onClick={() => setSel(i)} tabIndex={0} onKeyDown={(e) => e.key === 'Enter' && setSel(i)}><td>e{h.episode}</td><td>s{h.step}</td><td>a={h.action ?? '—'}</td><td>r={fmt(h.reward)}</td></tr>; })}</tbody></table>
          </div>
        </div>
      </div>
      </div>
      <div className="space-y-3">
      <div>
        <div className="label">Decision now</div>
        {shown?.qValues ? <VectorBars values={shown.qValues} labels={envDef?.actions.map((a, i) => `${i}: ${a}`).slice(0, shown.qValues.length)} highlight={shown.action} /> : <div className="muted">Press Play or Step to see Q-values.</div>}
      </div>
      {isHybridAlgo(algorithm) && circuit.data && <div><div className="label">Quantum layer (structure)</div><CircuitDiagram c={circuit.data} /></div>}
      {shown ? (
        <div className="space-y-2">
          <div className="text-sm space-y-1">
            <div>Episode <b>{shown.episode}</b> · Step <b>{shown.step}</b> · Length <b>{shown.episodeLength ?? shown.step}</b></div>
            <div>Action: <b>{shown.action ?? '—'}</b> {shown.actionName && <>({shown.actionName})</>}</div>
            <div>Step reward <b>{fmt(shown.reward)}</b> · Cumulative <b>{fmt(shown.cumulativeReward)}</b></div>
            <div>Terminated: <b>{String(shown.terminated)}</b> · Truncated: <b>{String(shown.truncated)}</b> {shown.terminationReason && `(${shown.terminationReason})`}</div>
            <div className="label mt-2">Observation</div>
            <table className="tbl"><tbody>{shown.observation.map((v, i) => <tr key={i}><td className="muted">{envDef?.obs[i] ?? `obs[${i}]`}</td><td className="font-mono tabular-nums">{fmt(v, 4)}</td></tr>)}</tbody></table>
          </div>
        </div>
      ) : <Empty title="No steps yet">Press Play or Step to start a session.</Empty>}
      </div>
      </div>
    </div>
  );
}

export default function Watch() {
  const health = useQ(['health'], (a) => a.health());
  const { watchSel, setWatchSel, loadedModelId, setLoadedModel } = useApp();
  const models = useQ(['models'], (a) => a.models());
  const [greedy, setGreedy] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [compare, setCompare] = useState(false);
  const [algoB, setAlgoB] = useState<AlgoId>('dqn');
  const [modelB, setModelB] = useState<string>('');
  const [trigger, setTrigger] = useState({ n: 0, cmd: '' });
  const algorithm = watchSel.algorithm ?? 'dqn';
  const items = (models.data?.items ?? []).filter((m) => m.status === 'available');
  const modelsFor = (a: AlgoId) => items.filter((m) => m.algorithm === a && m.environment === watchSel.environment);
  const modelId = watchSel.modelId ?? loadedModelId ?? undefined;
  const fire = (cmd: string) => setTrigger((t) => ({ n: t.n + 1, cmd }));
  void setLoadedModel;

  return (
    <div>
      <PageHeader title="Theatre" sub="Watch an agent interact with an environment. Frames and Q-values come from the Python backend; nothing is simulated in the browser unless Demo Data is on." />
      <div className="card mb-4 grid grid-cols-2 md:grid-cols-4 lg:grid-cols-7 gap-3 items-end">
        <Field label="Algorithm"><select className="input" value={algorithm} onChange={(e) => setWatchSel({ algorithm: e.target.value as AlgoId, modelId: undefined })}>{ALGO_IDS.map((a) => <option key={a} value={a}>{algoName(a)}</option>)}</select></Field>
        <Field label="Environment"><select className="input" value={watchSel.environment} onChange={(e) => setWatchSel({ environment: e.target.value, modelId: undefined })}>{ENVIRONMENTS.map((e) => <option key={e.id} value={e.id}>{e.name}</option>)}</select></Field>
        <Field label="Model / checkpoint"><select className="input" value={modelId ?? ''} onChange={(e) => setWatchSel({ modelId: e.target.value || undefined })}><option value="">(none / untrained)</option>{modelsFor(algorithm).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select></Field>
        <Field label="Seed"><input className="input" type="number" value={watchSel.seed} onChange={(e) => setWatchSel({ seed: Number(e.target.value) })} /></Field>
        <Field label="Speed"><select className="input" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>{[0.25, 0.5, 1, 2, 4].map((s) => <option key={s} value={s}>{s}×</option>)}</select></Field>
        <label className="flex items-center gap-2 text-sm pb-2"><input type="checkbox" checked={greedy} onChange={(e) => setGreedy(e.target.checked)} /> Greedy (eval) mode</label>
        <label className="flex items-center gap-2 text-sm pb-2 secondary"><input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} /> Side-by-side</label>
      </div>
      {compare && (
        <div className="card mb-4 flex gap-3 items-end flex-wrap secondary">
          <Field label="Agent B algorithm"><select className="input" value={algoB} onChange={(e) => { setAlgoB(e.target.value as AlgoId); setModelB(''); }}>{ALGO_IDS.map((a) => <option key={a} value={a}>{algoName(a)}</option>)}</select></Field>
          <Field label="Agent B model"><select className="input" value={modelB} onChange={(e) => setModelB(e.target.value)}><option value="">(none)</option>{modelsFor(algoB).map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}</select></Field>
          <div className="muted">Both agents use the same environment ({watchSel.environment}) and seed ({watchSel.seed}). Use the shared controls:</div>
          {['play', 'pause', 'step', 'reset'].map((c) => <button key={c} className="btn" onClick={() => fire(c)}>{c}</button>)}
        </div>
      )}
      {health.data?.renderingAvailable === false && <div className="card border-amber-400 mb-3 text-sm"><b>Video frames are unavailable on this backend.</b> Rendering needs the <code>pygame</code> package (and Box2D for LunarLander). Run <code>pip install pygame</code> in the project environment and restart the dashboard. Without it the agent still runs, but no picture is sent.</div>}
      <div className={compare ? 'grid xl:grid-cols-2 gap-4' : ''}>
        <Agent label="Agent A" algorithm={algorithm} environment={watchSel.environment} seed={watchSel.seed} modelId={modelId} greedy={greedy} speed={speed} trigger={compare ? trigger : { n: 0, cmd: '' }} />
        {compare && <Agent label="Agent B" algorithm={algoB} environment={watchSel.environment} seed={watchSel.seed} modelId={modelB || undefined} greedy={greedy} speed={speed} trigger={trigger} />}
      </div>
      <Recordings />
    </div>
  );
}
