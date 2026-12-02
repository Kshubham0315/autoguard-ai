import React from 'react';
import { Badge, Card } from '../components/UI';
import { RegisteredModel } from '../types';

export const ModelRegistryPage: React.FC<{ models: RegisteredModel[]; selectedModelId: string; onSelectModel: (id: string) => void }> = ({
  models,
  selectedModelId,
  onSelectModel,
}) => {
  const selected = models.find((m) => m.id === selectedModelId) || models[0];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-100">Model Registry</h1>
        <p className="text-sm text-slate-400">Registered ML models, SHA-256 verified artifacts, MLflow runs, and champion/challenger lineage.</p>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
        {models.map((m) => (
          <button
            key={m.id}
            onClick={() => onSelectModel(m.id)}
            className={`rounded-xl border p-4 text-left transition ${
              m.id === selected?.id ? 'border-blue-500 bg-navy-850' : 'border-navy-700/70 bg-navy-900 hover:border-navy-600'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100">{m.name}</span>
              <Badge label={m.operating_mode} variant={m.operating_mode === 'autonomous' ? 'violet' : 'blue'} />
            </div>
            <p className="mt-1 text-xs text-slate-400">{m.description || 'No description'}</p>
            <div className="mt-3 flex items-center gap-2 text-xs text-slate-400">
              <span>Task: {m.task_type}</span>
              <span>•</span>
              <span>{m.feature_names.length} features</span>
              <span>•</span>
              <span>{m.versions.length} versions</span>
            </div>
          </button>
        ))}
      </div>

      {selected && (
        <Card title={`Versions for ${selected.name}`} subtitle={`Champion Version ID: ${selected.champion_version_id || 'None'}`}>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-navy-700 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Version</th>
                  <th className="py-2 pr-4">Algorithm</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2 pr-4">Accuracy</th>
                  <th className="py-2 pr-4">F1</th>
                  <th className="py-2 pr-4">Latency (ms)</th>
                  <th className="py-2">Artifact SHA-256</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-navy-800">
                {selected.versions.map((v) => (
                  <tr key={v.id} className="text-slate-200">
                    <td className="py-2.5 pr-4 font-mono font-medium">{v.version}</td>
                    <td className="py-2.5 pr-4">{v.algorithm}</td>
                    <td className="py-2.5 pr-4">
                      <Badge
                        label={v.status}
                        variant={v.status === 'champion' ? 'green' : v.status === 'challenger' ? 'blue' : v.status === 'rejected' ? 'red' : 'slate'}
                      />
                    </td>
                    <td className="py-2.5 pr-4 font-mono">{v.metrics?.accuracy != null ? `${(Number(v.metrics.accuracy) * 100).toFixed(1)}%` : '-'}</td>
                    <td className="py-2.5 pr-4 font-mono">{v.metrics?.f1 != null ? `${(Number(v.metrics.f1) * 100).toFixed(1)}%` : '-'}</td>
                    <td className="py-2.5 pr-4 font-mono">{v.metrics?.latency_ms_per_sample ?? '-'}</td>
                    <td className="py-2.5 font-mono text-slate-400">{v.artifact_sha256.slice(0, 14)}...</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
};
