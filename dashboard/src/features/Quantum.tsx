import { useEffect, useMemo, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useApi, useQ } from '../api';
import { useApp } from '../store';
import { fetchObservationInfo } from '../api/inspect';
import type { CircuitDesc, ForwardResult, ObservationInfo } from '../api/types';
import { ENVIRONMENTS, isHybridAlgo } from '../config/registry';
import { Async, DataSourceBadge, Empty, ErrorBox, Field, PageHeader } from '../components/ui';
import { VectorBars } from '../components/charts';
import ObservationVisual from '../components/ObservationVisual';
import { fmt } from '../lib';
import { CircuitDiagram } from '../components/CircuitView';

const SLUG_OF: Record<string, string> = { 'CartPole-v1': 'cartpole', 'LunarLander-v3': 'lunarlander', maze_v2: 'maze_v2', 'MountainCar-v0': 'mountaincar' };

/** Environment description used when the backend one is unavailable (Demo Data mode): labels come from the static registry of THAT environment, never from another one. */
function fallbackInfo(envId: string): ObservationInfo | null {
  const e = ENVIRONMENTS.find((x) => x.id === envId);
  if (!e) return null;
  return {
    source: 'live', modelId: '', provenance: 'DEMO', envSlug: SLUG_OF[envId] ?? envId, envName: e.name, dimension: e.obs.length, modelInputDim: e.obs.length, matchesModel: true, labelsVerified: false,
    representation: `${e.name}: ${e.obs.length} observation values (static registry labels; not verified against a live environment).`, actions: e.actions,
    features: e.obs.map((name, index) => ({ index, name, unit: '', kind: 'continuous' as const, description: '', networkLo: -1, networkHi: 1, rawLo: null, rawHi: null })),
    scaling: { applied: false, kind: 'unknown', note: 'Scaling is not known in Demo Data mode.' }, sample: { seed: 0, networkInput: [], raw: e.obs.map(() => 0), derived: null, note: '' },
  } as ObservationInfo;
}

/** network input -> the environment's raw values (inverse of the bounds scaling the backend reports); identity when no scaling is applied. */
function toRaw(info: ObservationInfo, net: number[]): number[] {
  if (!info.scaling.applied) return net;
  return net.map((v, i) => { const f = info.features[i]; return f && f.rawLo !== null && f.rawHi !== null ? f.rawLo + ((v + 1) / 2) * (f.rawHi - f.rawLo) : v; });
}

function Chip({ children, tone = 'slate' }: { children: React.ReactNode; tone?: 'slate' | 'indigo' | 'amber' | 'sky' | 'emerald' }) {
  const t = { slate: 'bg-slate-100 border-slate-300 text-slate-800', indigo: 'bg-indigo-50 border-indigo-300 text-indigo-900', amber: 'bg-amber-50 border-amber-300 text-amber-900', sky: 'bg-sky-50 border-sky-300 text-sky-900', emerald: 'bg-emerald-50 border-emerald-300 text-emerald-900' }[tone];
  return <span className={`inline-block border rounded px-2 py-1 text-xs ${t}`}>{children}</span>;
}

export default function Quantum() {
  const api = useApi();
  const { quantumObs, quantumModelId, sendToQuantum, loadedModelId } = useApp();
  const models = useQ(['models'], (a) => a.models());
  const hq = (models.data?.items ?? []).filter((m) => isHybridAlgo(m.algorithm) && m.status === 'available');
  const [modelId, setModelId] = useState('');
  const [raw, setRaw] = useState<string[]>([]);
  const [initFor, setInitFor] = useState('');
  const [shots, setShots] = useState('');
  const [res, setRes] = useState<ForwardResult | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [sens, setSens] = useState<{ dim: number; delta: number[] }[] | null>(null);

  useEffect(() => { if (!modelId) setModelId(quantumModelId ?? (hq.find((m) => m.id === loadedModelId)?.id) ?? hq[0]?.id ?? ''); }, [hq, quantumModelId, loadedModelId, modelId]);
  const sel = hq.find((m) => m.id === modelId);
  const envId = sel?.environment ?? '';

  // The environment description (dimension, labels, units, scaling, maze layout) is read from the backend for the SELECTED model.
  const obsQ = useQuery({ queryKey: ['obs-info', modelId], queryFn: () => fetchObservationInfo(modelId), enabled: !!modelId && api.kind === 'http', retry: false, staleTime: 60_000 });
  const usingFallback = !obsQ.data && api.kind === 'mock';
  const info: ObservationInfo | null = obsQ.data ?? (usingFallback ? fallbackInfo(envId) : null);
  const dim = info?.dimension ?? 0;

  // Switching model resets everything that belongs to the previous environment (values, results, sensitivity).
  useEffect(() => { setRes(null); setSens(null); setErr(null); setInitFor(''); setRaw([]); }, [modelId]);
  useEffect(() => {
    if (!info || initFor === modelId) return;
    const start = info.sample.raw.length === info.dimension ? info.sample.raw : info.features.map(() => 0);  // a REAL observation of this environment, else zeros of the right length
    setRaw(start.map((v) => String(+v.toFixed(5)))); setInitFor(modelId);
  }, [info, initFor, modelId]);
  useEffect(() => {
    if (!quantumObs || !info || quantumObs.length !== info.dimension) return;
    setRaw(toRaw(info, quantumObs).map((v) => String(+v.toFixed(5))));  // Watch hands over the vector the NETWORK saw; show it as the environment's raw values
  }, [quantumObs, info]);

  const rawNums = useMemo(() => raw.map((s) => (s.trim() === '' ? NaN : Number(s))), [raw]);
  const valid = !!info && rawNums.length === dim && rawNums.every((v) => Number.isFinite(v));
  const lengthProblem = info && raw.length > 0 && raw.length !== dim ? `This model's environment (${info.envName}) has ${dim} observation values; ${raw.length} were entered.` : '';
  const setAt = (i: number, v: string) => setRaw((r) => r.map((x, k) => (k === i ? v : x)));
  const asText = raw.join(', ');
  const setFromText = (t: string) => setRaw(t.split(/[,\s]+/).filter(Boolean));

  const request = (values: number[], viaNetwork = false) => (api.kind === 'http' && !viaNetwork ? { modelId, rawObservation: values, shots: shots ? Number(shots) : undefined } : { modelId, observation: values, shots: shots ? Number(shots) : undefined });
  const seq = useRef(0);
  const [runs, setRuns] = useState(0);
  const [prevQ, setPrevQ] = useState<number[] | null>(null);
  const run = async () => {
    const n = ++seq.current;
    try {
      setErr(null); const r = await api.forward(request(rawNums));
      if (n !== seq.current) return;  // stale response
      setRes((old) => { setPrevQ(old?.stages.qValues.values ?? null); return r; }); setRuns((k) => k + 1);
    } catch (e) { if (n === seq.current) { setErr(e); setRes(null); } }
  };
  // Automatic, debounced REAL forward pass whenever an input changes.
  const key = `${modelId}|${initFor}|${raw.join(',')}|${shots}`;
  useEffect(() => {
    seq.current++;
    if (!modelId || initFor !== modelId || !valid) return;
    const t = setTimeout(run, 250);
    return () => clearTimeout(t);
  }, [key, valid]);
  // Optional sensitivity: perturbs each NETWORK-input dimension by +0.1 and re-runs the REAL forward pass via the backend.
  const sensitivity = async () => {
    try {
      setBusy(true); setErr(null);
      const b = await api.forward(request(rawNums));
      const base = b.stages.raw.networkInput ?? rawNums;
      const out = [];
      for (let i = 0; i < base.length; i++) { const p = [...base]; p[i] += 0.1; const r = await api.forward({ modelId, observation: p }); out.push({ dim: i, delta: r.stages.qValues.values.map((v, k) => v - b.stages.qValues.values[k]) }); }
      setSens(out);
    } catch (e) { setErr(e); } finally { setBusy(false); }
  };
  const circuit = useQ(['circuit', modelId], (a) => a.circuit(modelId), { enabled: !!modelId });
  const st = res?.stages;
  const arch = res?.architecture;
  const names = info?.features.map((f) => f.name) ?? [];
  const nQ = arch?.nQubits ?? circuit.data?.nQubits;
  const actionNames = arch?.actionLabels ?? info?.actions ?? [];
  const featNote = info?.labelsVerified === false ? ' Labels are not verified against a live environment.' : '';

  // Stage titles and captions are built from the SELECTED model's environment and the actual dimensions; nothing here is specific to one environment.
  const stageTitle = (i: number) => [
    `1. Raw environment observation · ${dim || '?'} value${dim === 1 ? '' : 's'}${info ? ` (${info.envName})` : ''}`,
    `2. Classical preprocessing (encoder) · ${arch ? `${arch.networkInputDim} → ${arch.encoderOutDim}` : dim ? `${dim} → ?` : ''} features`,
    `3. Quantum circuit input features · ${nQ ?? '?'} rotation angle${nQ === 1 ? '' : 's'}`,
    '4. Parameterized quantum circuit',
    `5. Quantum measurements · ${arch ? arch.nMeasurements : st?.measurement.expectations?.length ?? '?'} value${arch?.nMeasurements === 1 ? '' : 's'}`,
    `6. Classical decoder output · ${arch ? arch.nMeasurements : '?'} → ${arch?.nActions ?? actionNames.length ?? '?'}`,
    `7. Final action Q-values · ${actionNames.length || '?'} action${actionNames.length === 1 ? '' : 's'}`,
  ][i];
  const stageText = (i: number) => [
    `${info?.representation ?? 'The numbers the environment gives the agent.'}${featNote}`,
    `${info?.scaling.note ?? ''} ${arch ? `Ordinary neural-network code: an encoder MLP ${JSON.stringify(arch.encoderHidden)} maps the ${arch.networkInputDim}-value network input to ${arch.encoderOutDim} features, one per qubit.` : 'An ordinary neural network (encoder) maps the network input to one feature per qubit.'}`.trim(),
    `Each of the ${nQ ?? 'n'} features becomes a rotation angle θ = π·tanh(z) written into one qubit of the circuit. The number of qubits does not have to equal the number of raw observation values.`,
    'A sequence of gates with trainable parameters, tuned during training like network weights.',
    'Qubits are measured; expectation values/probabilities are read out. Exact simulation gives exact values; shot-based runs give noisy estimates.',
    `A classical layer converts the measured values into one number per action${arch && arch.decoderHidden.length ? ` (hidden layers ${JSON.stringify(arch.decoderHidden)})` : ''}.`,
    'The estimated long-term reward for each action; the agent picks the largest (greedy).',
  ][i];

  return (
    <div>
      <PageHeader title="Quantum Inspector" sub="Step through the HQDQN forward pass. All values and the circuit are returned by the backend; nothing here is hardcoded to a particular circuit or environment." source={res?.source} />
      <div className="card mb-4 text-sm bg-slate-50">
        <b>Transparency note:</b> {res?.execution ?? 'The execution mode (e.g. classical state-vector simulation vs. quantum hardware) is reported by the backend.'} If the circuit is simulated on a classical computer, it is a classical computation; this page makes no claim of quantum advantage.
      </div>
      <div className="card mb-4 grid md:grid-cols-4 gap-3 items-end">
        <Field label="HQDQN checkpoint"><select className="input" value={modelId} onChange={(e) => setModelId(e.target.value)}><option value="">(select)</option>{hq.map((m) => <option key={m.id} value={m.id}>{m.name} — {m.environment}</option>)}</select></Field>
        <div className="md:col-span-2"><Field label={info ? `Raw ${info.envName} observation (${dim} values: from the real environment; edit below)` : 'Raw environment observation'}>
          <input className="input font-mono" value={asText} onChange={(e) => setFromText(e.target.value)} placeholder={info ? `${dim} comma-separated numbers` : 'select a checkpoint first'} disabled={!info} /></Field></div>
        <Field label="Shots (blank = exact)"><input className="input" type="number" min={1} value={shots} onChange={(e) => setShots(e.target.value)} /></Field>
        {lengthProblem && <div className="md:col-span-4 text-sm text-amber-900 bg-amber-50 border border-amber-300 rounded px-3 py-2" role="alert">{lengthProblem} Expected: {names.join(', ')}.</div>}
        {obsQ.isError && <div className="md:col-span-4"><ErrorBox error={obsQ.error} /></div>}
        <div className="flex gap-2 md:col-span-4 flex-wrap">
          <button className="btn btn-primary" disabled={!modelId || busy || !valid} onClick={run}>Run again</button>
          <button className="btn" disabled={!modelId || busy || !valid} onClick={sensitivity}>Input sensitivity (+0.1 per network-input dimension)</button>
          <button className="btn" disabled={!info || busy} onClick={() => { if (info && info.sample.raw.length === dim) setRaw(info.sample.raw.map((v) => String(+v.toFixed(5)))); }}>Reset to a real sample</button>
          <button className="btn" disabled={!info} onClick={() => info && setRaw(info.features.map((f) => String(Math.min((info.scaling.applied ? f.rawHi : f.networkHi) ?? 0, Math.max((info.scaling.applied ? f.rawLo : f.networkLo) ?? 0, 0)))))}>Reset inputs</button>
          {quantumObs && <button className="btn" onClick={() => sendToQuantum(null)}>Clear observation from Watch</button>}
        </div>
      </div>
      {!models.isLoading && !hq.length && <div className="mb-4"><Empty title="No available HQDQN checkpoint">Train or register an HQDQN model (Models page) — or enable Demo Data to explore the interface.</Empty></div>}
      {!!err && <div className="mb-4"><ErrorBox error={err} /></div>}

      {info && raw.length === dim && (
        <div className="grid lg:grid-cols-2 gap-4 mb-4">
          <section className="card" aria-label="Observation sliders">
            <h2 className="h2">Move an input</h2>
            {info.features.map((f, i) => {
              const lo = (info.scaling.applied ? f.rawLo : f.networkLo) ?? -1, hi = (info.scaling.applied ? f.rawHi : f.networkHi) ?? 1;
              const bin = String(f.kind) === 'binary';
              return (
                <label key={i} className="flex items-center gap-3 py-1 text-sm">
                  <span className="w-40 truncate" title={f.description}>{f.name}</span>
                  <input type="range" className="slider flex-1" aria-label={f.name} min={lo} max={hi} step={bin ? 1 : (hi - lo) / 200} value={Number(raw[i]) || 0} onChange={(e) => setAt(i, e.target.value)} />
                  <input type="number" className="input !w-28 font-mono" step="any" value={raw[i]} onChange={(e) => setAt(i, e.target.value)} />
                </label>
              );
            })}
          </section>
          <section className="card" aria-live="polite">
            <h2 className="h2">Live Q-values</h2>
            {!res ? <div className="muted">Waiting for the backend…</div> : res.stages.qValues.values.map((q, k, all) => {
              const best = k === res.stages.qValues.selectedAction, max = Math.max(...all.map(Math.abs)) || 1, d = prevQ ? q - prevQ[k] : 0;
              return (
                <div key={k} className="mb-3">
                  <div className="flex justify-between text-sm"><span className={best ? 'font-bold' : ''}>{best ? '★ ' : ''}{actionNames[k] ?? `Action ${k}`}</span><span className="font-mono text-lg">{fmt(q, 4)} <span className="text-xs muted">{d ? `${d > 0 ? '▲' : '▼'} ${fmt(Math.abs(d), 4)}` : ''}</span></span></div>
                  <div className="h-3 rounded bg-slate-200"><div className="h-3 rounded transition-all duration-500" style={{ width: `${(Math.abs(q) / max) * 100}%`, background: best ? '#34d399' : '#818cf8' }} /></div>
                </div>
              );
            })}
            <p className="muted">Bar length is the magnitude; ★ marks the greedy action.</p>
          </section>
        </div>
      )}

      {info && (
        <section className="card mb-4" aria-label="Data flow of this model">
          <h2 className="h2">Data flow for this model ({info.envName})</h2>
          <div className="flex flex-wrap items-center gap-1 text-xs" data-testid="architecture-strip">
            <Chip tone="indigo">raw observation: {dim} values</Chip><span>→</span>
            <Chip tone={info.scaling.applied ? 'amber' : 'slate'}>{info.scaling.applied ? 'environment scaling to [-1, 1]' : 'no scaling'}</Chip><span>→</span>
            <Chip>encoder MLP{arch ? ` ${JSON.stringify(arch.encoderHidden)}` : ''} → {arch?.encoderOutDim ?? nQ ?? '?'} features</Chip><span>→</span>
            <Chip tone="sky">{nQ ?? '?'} rotation angles → {nQ ?? '?'}-qubit circuit</Chip><span>→</span>
            <Chip tone="sky">{arch?.nMeasurements ?? '?'} measured values</Chip><span>→</span>
            <Chip>decoder → {arch?.nActions ?? actionNames.length} Q-values</Chip>
            <span className="muted">({actionNames.join(' / ')})</span>
          </div>
          <p className="muted mt-2">The raw observation has {dim} value{dim === 1 ? '' : 's'}; the circuit has {nQ ?? 'n'} qubit{nQ === 1 ? '' : 's'}. They are connected by the classical encoder, not by any assumption that the two numbers match.{usingFallback ? ' (Demo Data: description from the static registry.)' : ''}</p>
        </section>
      )}

      <ol className="flex flex-wrap items-center gap-1 mb-4 text-xs" aria-label="Forward pass pipeline">
        {['Observation', 'Encoder', 'Angles', 'Circuit', 'Measurements', 'Decoder', 'Q-values'].map((n, i) => {
          const ok = !!st && !!([st.raw, st.preprocessed, st.encoded, circuit.data, st.measurement, st.decoded, st.qValues][i]);
          return <li key={n} className="flex items-center gap-1"><span className={`pill ${ok ? 'border-emerald-400 text-emerald-700' : 'border-slate-400'}`}>{i + 1}. {n}{st && !ok ? ' (unavailable)' : ''}</span>{i < 6 && <span>→</span>}</li>;
        })}
      </ol>

      <div className="grid lg:grid-cols-2 gap-4">
        <section className="card lg:col-span-2">
          <h2 className="h2">Circuit {circuit.data && <DataSourceBadge source={circuit.data.source} />}</h2>
          {!modelId ? <Empty title="Select a checkpoint to load its circuit" /> : (
            <Async q={circuit} isEmpty={(d) => !d.layers?.length} empty={<Empty title="Backend returned no circuit description" />}>
              {(c) => (<>
                <CircuitDiagram c={c} angles={st?.encoded?.values} z={st?.measurement.expectations} run={runs} />
                <div className="text-sm mt-2">{c.nQubits} qubits · {c.layers.length} layers · {c.measurement ?? 'measurement not specified'} · {c.execution ?? 'execution mode not reported'}</div>
                {c.parameters && <details className="mt-2"><summary className="cursor-pointer text-sm">Trainable parameters ({c.parameters.filter((p) => p.trainable).length})</summary>
                  <table className="tbl mt-1"><thead><tr><th>Name</th><th>Value</th><th>Trainable</th></tr></thead><tbody>{c.parameters.map((p) => <tr key={p.name}><td>{p.name}</td><td>{fmt(p.value, 4)}</td><td>{p.trainable ? 'yes' : 'no'}</td></tr>)}</tbody></table></details>}
              </>)}
            </Async>
          )}
        </section>

        {[0, 1, 2, 3, 4, 5, 6].map((i) => {
          const v = st && [st.raw, st.preprocessed, st.encoded, null, null, st.decoded, st.qValues][i];
          const stageLabels = i === 1 ? undefined : i === 2 ? (v?.values ?? []).map((_, k) => `θ${k}`) : i === 5 && !st?.decoded?.labels ? actionNames : v?.labels;
          return (
            <section key={i} className="card" data-testid={`stage-${i + 1}`}>
              <h3 className="font-semibold">{stageTitle(i)}</h3>
              <p className="muted mb-2">{stageText(i)}</p>
              {!res ? <div className="muted">{i === 0 && info ? `Expected input: ${names.join(', ')}.` : 'Run a forward pass to see values.'}</div>
                : i === 0 ? (
                  <div>
                    <ObservationVisual env={st!.raw.envSlug ?? info?.envSlug ?? ''} raw={st!.raw.values} info={info ?? undefined} />
                    <table className="tbl mt-2" data-testid="raw-table"><thead><tr><th>#</th><th>Feature</th><th>Raw value</th><th>Unit</th>{st!.raw.scaling?.applied && <th>Network input (scaled)</th>}</tr></thead>
                      <tbody>{st!.raw.values.map((val, k) => <tr key={k}><td>{k}</td><td>{st!.raw.labels?.[k] ?? `Feature ${k}`}</td><td className="font-mono">{fmt(val, 4)}</td><td>{st!.raw.units?.[k] ?? ''}</td>{st!.raw.scaling?.applied && <td className="font-mono">{fmt(st!.raw.networkInput?.[k] ?? NaN, 4)}</td>}</tr>)}</tbody></table>
                    {st!.raw.derived && <p className="text-sm mt-1">Agent cell (row {st!.raw.derived.agentCell[0]}, column {st!.raw.derived.agentCell[1]}) · goal cell (row {st!.raw.derived.goalCell[0]}, column {st!.raw.derived.goalCell[1]}). <span className="muted">{st!.raw.derived.note}</span></p>}
                    {st!.raw.scaling && <p className="muted">{st!.raw.scaling.note}</p>}
                  </div>
                ) : i === 3 ? <div className="text-sm">Circuit structure is shown above. Intermediate quantum state is not exposed as a vector unless the backend provides probabilities (see Measurements).</div>
                  : i === 4 ? (
                    <div>
                      <span className={`pill ${st!.measurement.exact ? 'border-emerald-300 bg-emerald-50' : 'border-orange-300 bg-orange-50'}`}>{st!.measurement.exact ? 'Exact simulation values' : `Shot-based estimate (${st!.measurement.shots} shots)`}</span>
                      {st!.measurement.expectations && <><div className="label mt-2">Expectation values per qubit</div><VectorBars values={st!.measurement.expectations} labels={st!.measurement.expectations.map((_, k) => `q${k}`)} height={130} /></>}
                      {st!.measurement.probabilities && <><div className="label mt-2">Basis-state probabilities</div><VectorBars values={st!.measurement.probabilities} labels={st!.measurement.basisLabels} color="#22d3ee" height={130} /></>}
                      {st!.measurement.note && <p className="muted">{st!.measurement.note}</p>}
                    </div>
                  ) : v ? (
                    <div>
                      <VectorBars values={v.values} labels={stageLabels} highlight={i === 6 ? st!.qValues.selectedAction : undefined} height={130} />
                      <div className="font-mono text-xs mt-1 break-all">[{v.values.map((x) => fmt(x, 4)).join(', ')}]</div>
                      {(i === 5 || i === 6) && stageLabels && stageLabels.length === v.values.length && (
                        <ul className="text-xs mt-1 flex flex-wrap gap-x-4 gap-y-0.5" data-testid={`named-values-${i + 1}`}>
                          {v.values.map((x, k) => <li key={k} className={i === 6 && k === st!.qValues.selectedAction ? 'font-semibold text-indigo-700' : ''}>{stageLabels[k]}: <span className="font-mono">{fmt(x, 4)}</span>{i === 6 && k === st!.qValues.selectedAction ? ' ← greedy action' : ''}</li>)}
                        </ul>
                      )}
                      {v.note && <p className="muted">{v.note}</p>}
                    </div>
                  ) : <div className="muted">Backend did not provide this stage.</div>}
            </section>
          );
        })}

        {res?.baselineQValues && <section className="card"><h3 className="font-semibold">Classical baseline Q-values</h3><p className="muted">From a corresponding classical model reported by the backend.</p><VectorBars values={res.baselineQValues.values} labels={actionNames.length ? actionNames : res.baselineQValues.labels} height={130} /><p className="muted">{res.baselineQValues.note}</p></section>}
        {sens && <section className="card"><h3 className="font-semibold">Input sensitivity</h3><p className="muted">Change in each Q-value after adding 0.1 to one network-input dimension (real forward passes). For scaled environments the unit is the scaled input, not the physical unit.</p>
          <table className="tbl"><thead><tr><th>Perturbed input</th>{sens[0].delta.map((_, k) => <th key={k}>ΔQ({actionNames[k] ?? k})</th>)}</tr></thead><tbody>{sens.map((s) => <tr key={s.dim}><td>{names[s.dim] ?? `Feature ${s.dim}`}</td>{s.delta.map((d, k) => <td key={k} className="font-mono">{fmt(d, 4)}</td>)}</tr>)}</tbody></table></section>}
      </div>
    </div>
  );
}
