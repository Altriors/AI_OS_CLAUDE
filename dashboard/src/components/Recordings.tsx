import { useQ } from '../api';

/** Past recordings made with the Record button. Lists what the backend reports (GET /api/recordings); nothing is invented. */
export default function Recordings() {
  const q = useQ(['recordings'], (a) => a.recordings(), { refetchInterval: 15000 });
  const items = [...(q.data?.items ?? [])].sort((a, b) => String(b.createdAt ?? '').localeCompare(String(a.createdAt ?? '')));
  return (
    <section className="card mt-4" aria-label="Previous recordings">
      <h2 className="h2">Previous recordings</h2>
      {q.isError ? <p className="muted">Could not load recordings from the backend.</p>
        : !items.length ? <p className="muted">No recordings yet. Press Record while an agent is playing; the video appears here when you stop.</p>
        : <div className="grid md:grid-cols-2 xl:grid-cols-3 gap-4">
            {items.map((r) => (
              <figure key={r.id} className="space-y-1">
                <video controls preload="metadata" className="w-full rounded-lg bg-black" src={r.url ?? `/videos/${r.id}`} />
                <figcaption className="text-xs muted">{[r.algorithm, r.environment, r.createdAt, r.frames ? `${r.frames} frames` : null].filter(Boolean).join(' · ')}</figcaption>
              </figure>
            ))}
          </div>}
    </section>
  );
}
