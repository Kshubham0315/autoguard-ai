import React from 'react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Badge, Card, MetricCard, severityVariant } from '../components/UI';
import { AuditEvent, EarlyWarning, Incident, MonitoringWindow, RegisteredModel } from '../types';

interface Props {
  models: RegisteredModel[];
  windows: MonitoringWindow[];
  incidents: Incident[];
  earlyWarning: EarlyWarning | null;
  auditEvents: AuditEvent[];
  onRunWorkflow: () => void;
  busy: boolean;
}

export const OverviewPage: React.FC<Props> = ({
  models,
  windows,
  incidents,
  earlyWarning,
  auditEvents,
  onRunWorkflow,
  busy,
}) => {
  const latestWin = windows[0];
  const openIncidents = incidents.filter((i) => i.status !== 'resolved');
  const score = latestWin?.reliability_score ?? 100;
  const chartData = [...windows]
    .reverse()
    .map((w, idx) => ({ idx: `W${idx + 1}`, score: w.reliability_score, p95: w.latency_p95 }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Overview Command Center</h1>
          <p className="text-sm text-slate-400">Real-time ML reliability posture, active incidents, and autonomous agent telemetry.</p>
        </div>
        <button
          onClick={onRunWorkflow}
          disabled={busy || models.length === 0}
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-blue-500 disabled:opacity-50"
        >
          {busy ? 'Running Agent Team...' : 'Run Autonomous Reliability Cycle'}
        </button>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Model Reliability Score"
          value={`${score.toFixed(1)} / 100`}
          sub={latestWin?.score_breakdown?.critical_cap_applied ? 'Critical failure cap active' : 'Composite weighted health'}
          tone={score >= 80 ? 'good' : score >= 60 ? 'warn' : 'bad'}
        />
        <MetricCard label="Registered Models" value={models.length} sub={`${models[0]?.versions?.length ?? 0} tracked versions`} />
        <MetricCard
          label="Active Incidents"
          value={openIncidents.length}
          sub={`${incidents.length} total recorded`}
          tone={openIncidents.length === 0 ? 'good' : 'warn'}
        />
        <MetricCard
          label="Early Warning Risk"
          value={earlyWarning ? `${(earlyWarning.risk_score * 100).toFixed(0)}%` : 'N/A'}
          sub={earlyWarning ? `Level: ${earlyWarning.risk_level.toUpperCase()}` : 'Select a model'}
          tone={earlyWarning?.risk_level === 'high' ? 'bad' : earlyWarning?.risk_level === 'medium' ? 'warn' : 'good'}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card title="Reliability Score Trajectory" subtitle="Composite 0-100 health across monitoring windows" className="lg:col-span-2">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData}>
                <defs>
                  <linearGradient id="scoreGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="idx" stroke="#64748b" fontSize={12} />
                <YAxis domain={[0, 100]} stroke="#64748b" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: '#0b1020', borderColor: '#223052', color: '#f1f5f9' }} />
                <Area type="monotone" dataKey="score" stroke="#3b82f6" strokeWidth={2} fill="url(#scoreGrad)" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card title="Score Dimension Breakdown" subtitle="Explainable reliability factors">
          {latestWin?.score_breakdown?.components ? (
            <div className="space-y-3">
              {Object.entries(latestWin.score_breakdown.components).map(([k, val]) => (
                <div key={k}>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="capitalize text-slate-300">{k.replace('_', ' ')}</span>
                    <span className="font-mono text-slate-200">{Number(val).toFixed(1)}</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-navy-800">
                    <div className="h-full rounded-full bg-gradient-to-r from-blue-500 to-violet-500" style={{ width: `${Math.min(100, Number(val))}%` }} />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-400">No monitoring window computed yet.</p>
          )}
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card title="Recent Incidents" subtitle="Latest automated detections & RCA">
          <div className="space-y-3">
            {incidents.slice(0, 5).map((inc) => (
              <div key={inc.id} className="flex items-start justify-between gap-3 rounded-lg border border-navy-800 bg-navy-950/60 p-3">
                <div>
                  <div className="text-sm font-medium text-slate-200">{inc.title}</div>
                  <div className="mt-1 text-xs text-slate-400">{inc.summary.slice(0, 110)}...</div>
                </div>
                <div className="flex shrink-0 flex-col items-end gap-1">
                  <Badge label={inc.severity} variant={severityVariant(inc.severity)} />
                  <Badge label={inc.status} variant="slate" />
                </div>
              </div>
            ))}
            {incidents.length === 0 && <p className="text-xs text-slate-400">No incidents recorded.</p>}
          </div>
        </Card>

        <Card title="Recent Audit Stream" subtitle="Immutable control-plane events">
          <div className="space-y-2">
            {auditEvents.slice(0, 6).map((ev) => (
              <div key={ev.id} className="flex items-center justify-between rounded-lg border border-navy-800 bg-navy-950/50 px-3 py-2 text-xs">
                <div>
                  <span className="font-mono text-blue-400">{ev.action}</span>
                  <span className="ml-2 text-slate-400">by {ev.actor}</span>
                </div>
                <Badge label={ev.status} variant={ev.status === 'success' ? 'green' : 'amber'} />
              </div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
};
