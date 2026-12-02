import React, { useState } from 'react';
import { Badge, Card, severityVariant } from '../components/UI';
import { Incident } from '../types';

interface Props {
  incidents: Incident[];
  onInvestigate: () => void;
  onUpdateStatus: (id: string, status: string) => void;
  busy: boolean;
}

export const IncidentCenterPage: React.FC<Props> = ({ incidents, onInvestigate, onUpdateStatus, busy }) => {
  const [selectedId, setSelectedId] = useState<string>(incidents[0]?.id || '');
  const selected = incidents.find((i) => i.id === selectedId) || incidents[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Incident & Root Cause Center</h1>
          <p className="text-sm text-slate-400">Evidence-backed root cause hypotheses, SHAP attributions, and decision timelines.</p>
        </div>
        <button
          onClick={onInvestigate}
          disabled={busy}
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-500 disabled:opacity-50"
        >
          {busy ? 'Investigating...' : 'Trigger New RCA Investigation'}
        </button>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <Card title="Incidents" className="lg:col-span-1">
          <div className="space-y-2">
            {incidents.map((inc) => (
              <button
                key={inc.id}
                onClick={() => setSelectedId(inc.id)}
                className={`w-full rounded-lg border p-3 text-left transition ${
                  inc.id === selected?.id ? 'border-blue-500 bg-navy-850' : 'border-navy-800 bg-navy-950/60 hover:border-navy-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <Badge label={inc.severity} variant={severityVariant(inc.severity)} />
                  <Badge label={inc.status} variant="slate" />
                </div>
                <div className="mt-2 text-xs font-medium text-slate-200">{inc.title}</div>
                <div className="mt-1 text-[11px] text-slate-400">{new Date(inc.created_at).toLocaleString()}</div>
              </button>
            ))}
            {incidents.length === 0 && <p className="text-xs text-slate-400">No incidents yet.</p>}
          </div>
        </Card>

        {selected && (
          <div className="space-y-6 lg:col-span-2">
            <Card
              title={selected.title}
              subtitle={`Trigger: ${selected.trigger_type} | Suspicious features: ${selected.suspicious_features.join(', ') || 'None'}`}
              action={
                <div className="flex gap-2">
                  <button
                    onClick={() => onUpdateStatus(selected.id, 'resolved')}
                    className="rounded-md bg-emerald-600/20 px-3 py-1 text-xs font-medium text-emerald-300 hover:bg-emerald-600/30"
                  >
                    Mark Resolved
                  </button>
                </div>
              }
            >
              <p className="text-sm text-slate-300">{selected.summary}</p>
            </Card>

            <Card title="Competing Root Cause Hypotheses" subtitle="Ranked by supporting evidence — statistical association is not presented as proven causation">
              <div className="space-y-3">
                {selected.hypotheses.map((h) => (
                  <div key={h.id} className="rounded-lg border border-navy-800 bg-navy-950/60 p-4">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-medium text-slate-100">{h.hypothesis}</span>
                      <Badge label={`Confidence ${(h.confidence * 100).toFixed(0)}%`} variant="violet" />
                    </div>
                    <p className="mt-2 text-xs text-amber-300/90">Uncertainty: {h.uncertainty_note}</p>
                    <p className="mt-1 text-xs text-blue-300">Recommended: {h.recommended_action}</p>
                    <pre className="mt-2 overflow-x-auto rounded bg-navy-900 p-2 font-mono text-[11px] text-slate-400">
                      {JSON.stringify(h.evidence_json, null, 2)}
                    </pre>
                  </div>
                ))}
              </div>
            </Card>

            <Card title="Explainable Decision Timeline">
              <div className="space-y-2 border-l border-navy-700 pl-4">
                {(selected.timeline_json || []).map((t, idx) => (
                  <div key={idx} className="relative text-xs">
                    <span className="font-mono font-semibold text-blue-400">{t.stage}</span>
                    <span className="ml-2 text-slate-300">{t.detail}</span>
                    <div className="text-[11px] text-slate-500">{t.timestamp}</div>
                  </div>
                ))}
              </div>
            </Card>
          </div>
        )}
      </div>
    </div>
  );
};
