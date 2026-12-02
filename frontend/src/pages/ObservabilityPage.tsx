import React from 'react';
import { Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Badge, Card, MetricCard, severityVariant } from '../components/UI';
import { DriftEvent, MonitoringWindow } from '../types';

interface Props {
  windows: MonitoringWindow[];
  drifts: DriftEvent[];
  onRunDriftCheck: () => void;
  busy: boolean;
}

export const ObservabilityPage: React.FC<Props> = ({ windows, drifts, onRunDriftCheck, busy }) => {
  const latestWin = windows[0];
  const latestDrift = drifts[0];

  const featureData = latestDrift
    ? Object.entries(latestDrift.feature_drifts || {})
        .filter(([k, v]) => !k.startsWith('_') && typeof v === 'object')
        .map(([k, v]: [string, any]) => ({ feature: k.slice(0, 16), psi: v.psi, jsd: v.jsd }))
        .sort((a, b) => b.psi - a.psi)
        .slice(0, 10)
    : [];

  const latencyData = [...windows]
    .reverse()
    .map((w, i) => ({ w: `W${i + 1}`, p50: w.latency_p50, p95: w.latency_p95, p99: w.latency_p99 }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Observability & Drift Telemetry</h1>
          <p className="text-sm text-slate-400">PSI, KS-test, Jensen-Shannon divergence, latency percentiles, and data quality.</p>
        </div>
        <button
          onClick={onRunDriftCheck}
          disabled={busy}
          className="rounded-lg bg-violet-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-violet-500 disabled:opacity-50"
        >
          {busy ? 'Analyzing...' : 'Run Statistical Drift Check'}
        </button>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="Prediction Volume" value={latestWin?.prediction_count ?? 0} sub={`Throughput: ${latestWin?.throughput_rps ?? 0} req/s`} />
        <MetricCard label="Latency p95" value={`${latestWin?.latency_p95 ?? 0} ms`} sub={`p50: ${latestWin?.latency_p50 ?? 0} ms | p99: ${latestWin?.latency_p99 ?? 0} ms`} />
        <MetricCard label="Missing / Schema Err" value={`${((latestWin?.missing_rate ?? 0) * 100).toFixed(1)}%`} sub={`Schema errors: ${((latestWin?.schema_error_rate ?? 0) * 100).toFixed(1)}%`} />
        <MetricCard
          label="Latest Max PSI"
          value={latestDrift ? latestDrift.score.toFixed(3) : '0.000'}
          sub={latestDrift ? `Severity: ${latestDrift.severity.toUpperCase()}` : 'No drift checks yet'}
          tone={latestDrift && latestDrift.score >= 0.2 ? 'bad' : 'good'}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Top Feature Drift (PSI)" subtitle="Practical significance threshold: PSI >= 0.20">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={featureData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="feature" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: '#0b1020', borderColor: '#223052' }} />
                <Bar dataKey="psi" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Prediction Latency Percentiles" subtitle="p50, p95, and p99 latency (ms)">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={latencyData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="w" stroke="#64748b" fontSize={12} />
                <YAxis stroke="#64748b" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: '#0b1020', borderColor: '#223052' }} />
                <Line type="monotone" dataKey="p50" stroke="#10b981" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="p95" stroke="#3b82f6" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="p99" stroke="#f59e0b" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>

      <Card title="Drift Event History" subtitle="Separating statistical significance (KS p-value) from practical impact (PSI/JSD)">
        <div className="space-y-2">
          {drifts.map((d) => (
            <div key={d.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-navy-800 bg-navy-950/60 p-3 text-xs">
              <div className="max-w-2xl">
                <div className="font-medium text-slate-200">{d.drift_type} — {d.detector_name}</div>
                <div className="mt-0.5 text-slate-400">{d.summary}</div>
              </div>
              <div className="flex items-center gap-2">
                <Badge label={`PSI ${d.score.toFixed(3)}`} variant="blue" />
                <Badge label={d.severity} variant={severityVariant(d.severity)} />
              </div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
};
