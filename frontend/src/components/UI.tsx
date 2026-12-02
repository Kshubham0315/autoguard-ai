import React from 'react';

export const Card: React.FC<{ title?: string; subtitle?: string; action?: React.ReactNode; children: React.ReactNode; className?: string }> = ({
  title,
  subtitle,
  action,
  children,
  className = '',
}) => (
  <div className={`rounded-xl border border-navy-700/70 bg-navy-900/90 p-5 shadow-lg shadow-black/20 ${className}`}>
    {(title || action) && (
      <div className="mb-4 flex items-start justify-between gap-4">
        <div>
          {title && <h3 className="text-sm font-semibold tracking-wide text-slate-100">{title}</h3>}
          {subtitle && <p className="mt-0.5 text-xs text-slate-400">{subtitle}</p>}
        </div>
        {action}
      </div>
    )}
    {children}
  </div>
);

export const MetricCard: React.FC<{
  label: string;
  value: string | number;
  sub?: string;
  tone?: 'default' | 'good' | 'warn' | 'bad';
}> = ({ label, value, sub, tone = 'default' }) => {
  const toneCls =
    tone === 'good'
      ? 'text-emerald-400'
      : tone === 'warn'
        ? 'text-amber-400'
        : tone === 'bad'
          ? 'text-rose-400'
          : 'text-slate-100';
  return (
    <div className="rounded-xl border border-navy-700/70 bg-navy-900/90 p-4">
      <div className="text-xs font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className={`mt-2 text-2xl font-semibold tabular-nums ${toneCls}`}>{value}</div>
      {sub && <div className="mt-1 text-xs text-slate-400">{sub}</div>}
    </div>
  );
};

export const Badge: React.FC<{ label: string; variant?: 'blue' | 'violet' | 'green' | 'amber' | 'red' | 'slate' }> = ({
  label,
  variant = 'slate',
}) => {
  const styles: Record<string, string> = {
    blue: 'bg-blue-500/15 text-blue-300 border-blue-500/30',
    violet: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
    green: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
    amber: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
    red: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
    slate: 'bg-slate-700/40 text-slate-300 border-slate-600/40',
  };
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${styles[variant]}`}>
      {label}
    </span>
  );
};

export function severityVariant(sev: string): 'green' | 'blue' | 'amber' | 'red' | 'slate' {
  switch (sev?.toLowerCase()) {
    case 'critical':
    case 'high':
      return 'red';
    case 'medium':
      return 'amber';
    case 'low':
      return 'blue';
    case 'none':
      return 'green';
    default:
      return 'slate';
  }
}
