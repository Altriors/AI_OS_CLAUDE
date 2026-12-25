# UH-QDQN Research Dashboard (frontend only)

React + TypeScript + Vite + Tailwind + Recharts + Zustand + TanStack Query + React Router (HashRouter).
No backend, training engine or quantum simulator is included — it talks to the existing Python UH-QDQN project through the API in `docs/API_CONTRACT.md`.

## Install & run (Windows / any OS)
Requires Node.js 18+.
```
npm install
npm run dev        # http://localhost:5173
npm run build      # outputs dist/
npm run preview
```

## Mock vs. real backend
- **Default:** real HTTP adapter (`src/api/http.ts`) pointed at `VITE_API_BASE_URL` (default `http://localhost:8000`). With no backend you see honest empty/disconnected states.
- **Demo Data toggle** (top bar, off by default) switches to the synthetic adapter in `src/api/mock/`. A banner appears on every page; all names are `demo-*`, all data tagged *Synthetic Demo*.
- To change the backend URL: copy `.env.example` to `.env` and edit `VITE_API_BASE_URL`.
- To remove all synthetic data: delete `src/api/mock/` and change `src/api/index.ts` (`getApi` returns `httpApi`; remove the demo toggle in `Shell.tsx`).

## Serving the build from the Python project
Routing is hash-based and `base` is `./`, so `dist/` works from any path without rewrites. Example (FastAPI):
```python
from fastapi.staticfiles import StaticFiles
app.mount("/", StaticFiles(directory="dashboard/dist", html=True), name="ui")  # mount AFTER /api routes
```
If served from the same origin, set `VITE_API_BASE_URL=` (empty → relative URLs are NOT supported; use the full origin, e.g. `http://localhost:8000`) before building. Otherwise enable CORS on the backend for `http://localhost:5173`.

## Offline
All assets are bundled; no CDN, remote fonts or external APIs. `npm install` needs internet once; afterwards `dist/` runs fully offline (system fonts: Segoe UI on Windows).

## Structure
`src/api/` client, types, `mock/` · `src/config/` registries · `src/features/` 8 pages · `src/components/` shared UI · `src/content/` editable text (`[[FILL IN]]` placeholders) · `src/store.ts` global state · `docs/` contract + checklist.

## Known limitations (first version)
Not yet tested against a real backend; the circuit/forward payload shapes are proposals; Maze V2 action/observation labels are `[[FILL IN]]` in `src/config/registry.ts`; Watch history is kept in the page (cleared on navigation) while training runs persist globally.
