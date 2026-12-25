import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';

export function VectorBars({ values, labels, highlight, color = '#4f46e5', height = 180 }: {
  values: number[]; labels?: string[]; highlight?: number; color?: string; height?: number;
}) {
  const data = values.map((v, i) => ({ name: labels?.[i] ?? String(i), v }));
  return (
    <div style={{ height }} role="img" aria-label="Bar chart of vector values">
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} />
          <YAxis tick={{ fontSize: 11 }} width={44} />
          <Tooltip />
          <Bar dataKey="v" isAnimationActive={false}>
            {data.map((_, i) => <Cell key={i} fill={highlight === i ? '#dc2626' : color} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function MiniChart({ title, data, keys, height = 150 }: {
  title: string; data: Record<string, number | undefined>[]; keys: { key: string; color: string; name?: string }[]; height?: number;
}) {
  const has = data.some((d) => keys.some((k) => d[k.key] !== undefined));
  return (
    <div className="card !p-3">
      <div className="text-xs font-semibold text-slate-600 mb-1">{title}</div>
      {has ? (
        <div style={{ height }}>
          <ResponsiveContainer>
            <LineChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="step" tick={{ fontSize: 10 }} />
              <YAxis tick={{ fontSize: 10 }} width={44} domain={['auto', 'auto']} />
              <Tooltip />
              {keys.map((k) => <Line key={k.key} type="monotone" dataKey={k.key} name={k.name ?? k.key} stroke={k.color} dot={false} strokeWidth={1.6} isAnimationActive={false} connectNulls />)}
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : <div className="muted py-8 text-center">Not provided by backend</div>}
    </div>
  );
}
