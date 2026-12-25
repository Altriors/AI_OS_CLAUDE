export const mean = (a: number[]) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : NaN);
export const std = (a: number[]) => {
  if (a.length < 2) return NaN;
  const m = mean(a);
  return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1));
};
export const fmt = (v: number | undefined | null, d = 2) =>
  v === undefined || v === null || Number.isNaN(v) ? '—' : Math.abs(v) >= 1e5 ? v.toExponential(2) : v.toFixed(d);
export const fmtBytes = (b?: number) => (b === undefined ? '—' : b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${(b / 1e3).toFixed(1)} kB`);
export const fmtTime = (s?: number) => {
  if (s === undefined) return '—';
  const m = Math.floor(s / 60);
  return m > 0 ? `${m}m ${Math.round(s % 60)}s` : `${s.toFixed(0)}s`;
};
export function movingAvg(a: number[], w: number): number[] {
  if (w <= 1) return a;
  return a.map((_, i) => mean(a.slice(Math.max(0, i - w + 1), i + 1)));
}
export function auc(curve: { step: number; reward: number }[]): number {
  let s = 0;
  for (let i = 1; i < curve.length; i++) s += ((curve[i].reward + curve[i - 1].reward) / 2) * (curve[i].step - curve[i - 1].step);
  return s;
}
export function download(name: string, text: string, mime = 'text/plain') {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = document.createElement('a');
  a.href = url; a.download = name; a.click();
  URL.revokeObjectURL(url);
}
export function toCSV(rows: Record<string, unknown>[]): string {
  if (!rows.length) return '';
  const cols = Object.keys(rows[0]);
  const esc = (v: unknown) => `"${String(v ?? '').replace(/"/g, '""')}"`;
  return [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n');
}
export function flatten(o: unknown, prefix = '', out: Record<string, string> = {}): Record<string, string> {
  if (o && typeof o === 'object' && !Array.isArray(o)) for (const [k, v] of Object.entries(o)) flatten(v, prefix ? `${prefix}.${k}` : k, out);
  else out[prefix] = JSON.stringify(o);
  return out;
}
