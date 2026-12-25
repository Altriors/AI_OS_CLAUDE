import { useEffect } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { useApp } from '../store';
import { useQ } from '../api';

const NAV: [string, string][] = [
  ['/', 'Pulse'], ['/monitor', 'Live Monitor'], ['/benchmark', 'Benchmark & Results'], ['/watch', 'Theatre'], ['/train', 'Training'], ['/compare', 'Comparison'],
  ['/quantum', 'Quantum Inspector'], ['/models', 'Models & Checkpoints'], ['/experiments', 'Experiments'], ['/about', 'About & Methodology'],
];

export default function Shell() {
  const { demo, setDemo, presentation, setPresentation, loadedModelId, runs, activeRunId } = useApp();
  const health = useQ(['health'], (a) => a.health(), { refetchInterval: 5000 });
  useEffect(() => { document.documentElement.classList.toggle('presentation', presentation); }, [presentation]);
  const connected = health.data?.status === 'ok';
  const run = activeRunId ? runs[activeRunId] : undefined;
  const training = run && (run.status === 'running' || run.status === 'paused') ? run : undefined;

  return (
    <div className="min-h-screen flex flex-col">
      {demo && (
        <div role="alert" className="bg-amber-400 text-amber-950 text-sm font-semibold text-center px-3 py-1.5">
          SYNTHETIC DEMO DATA ENABLED — everything shown is generated for interface demonstration and is NOT research data.
        </div>
      )}
      <header className="sticky top-0 z-20 bg-white border-b border-slate-200">
        <div className="flex items-center gap-3 flex-wrap px-5 py-3">
          <div className="text-lg font-bold text-blue-900">HQDQN Research Platform</div><div className="flex-1" />
        <span className={`pill ${connected ? 'border-emerald-400 text-emerald-700' : demo ? 'border-amber-400 text-amber-300' : 'border-red-400 text-red-300'}`} title="Backend connection">
          ● {connected ? (demo ? 'Mock adapter' : 'Backend connected') : health.isLoading ? 'Connecting…' : 'Backend disconnected'}
        </span>
        <span className="pill border-slate-500 text-slate-600 secondary" title="Currently loaded model">Model: {loadedModelId ?? 'none'}</span>
        {training && <span className="pill border-indigo-400 text-indigo-200 secondary">Training: {training.id} ({training.status})</span>}
        <label className="flex items-center gap-1 text-sm cursor-pointer"><input type="checkbox" checked={demo} onChange={(e) => setDemo(e.target.checked)} /> Demo Data</label>
        <label className="flex items-center gap-1 text-sm cursor-pointer"><input type="checkbox" checked={presentation} onChange={(e) => setPresentation(e.target.checked)} /> Presentation</label>
        </div>
        <nav aria-label="Main" className="flex gap-1 overflow-x-auto px-4 pb-2">
          {NAV.map(([to, label]) => <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => `whitespace-nowrap px-4 py-2 rounded-full text-sm ${isActive ? 'bg-blue-900 text-white' : 'text-slate-700 hover:bg-slate-100'}`}>{label}</NavLink>)}
        </nav>
      </header>
      <div className="flex flex-1 min-h-0">
        <main className="flex-1 min-w-0 p-4 lg:p-6 w-full max-w-[1500px] mx-auto"><Outlet /></main>
      </div>
    </div>
  );
}
