import React from 'react'

export function CongestionBadge({ level }: { level?: string | null }) {
  if (!level) {
    return (
      <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600 border border-slate-200">
        N/A
      </span>
    )
  }
  const styles: Record<string, string> = {
    Low: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    Moderate: 'bg-amber-50 text-amber-700 border-amber-200',
    High: 'bg-rose-50 text-rose-700 border-rose-200',
  }
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${styles[level] || 'bg-slate-100 text-slate-700 border-slate-200'}`}>
      <span
        className={`h-1.5 w-1.5 rounded-full ${
          level === 'Low' ? 'bg-emerald-500' : level === 'Moderate' ? 'bg-amber-500' : 'bg-rose-500'
        }`}
      />
      {level}
    </span>
  )
}

export function StatusBadge({ status }: { status: string }) {
  const map: Record<string, string> = {
    completed: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    available: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    ok: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    running: 'bg-blue-50 text-blue-700 border-blue-200',
    queued: 'bg-sky-50 text-sky-700 border-sky-200',
    interrupted: 'bg-amber-50 text-amber-700 border-amber-200',
    insufficient_history: 'bg-amber-50 text-amber-800 border-amber-200',
    failed: 'bg-rose-50 text-rose-700 border-rose-200',
    unavailable: 'bg-slate-100 text-slate-600 border-slate-300',
  }
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${map[status] || 'bg-slate-100 text-slate-700 border-slate-200'}`}>
      {status.replace(/_/g, ' ')}
    </span>
  )
}

export function KpiCard({
  title,
  value,
  subtitle,
  icon,
  accent = 'blue',
}: {
  title: string
  value: React.ReactNode
  subtitle?: string
  icon?: React.ReactNode
  accent?: 'blue' | 'navy' | 'emerald' | 'amber' | 'rose'
}) {
  const bar: Record<string, string> = {
    blue: 'bg-blue-600',
    navy: 'bg-slate-800',
    emerald: 'bg-emerald-600',
    amber: 'bg-amber-500',
    rose: 'bg-rose-600',
  }
  return (
    <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className={`absolute inset-y-0 left-0 w-1 ${bar[accent]}`} />
      <div className="flex items-start justify-between gap-2 pl-2">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">{title}</p>
          <div className="mt-1.5 text-2xl font-bold text-slate-900 tabular-nums">{value}</div>
          {subtitle && <p className="mt-1 text-xs text-slate-500">{subtitle}</p>}
        </div>
        {icon && <div className="rounded-lg bg-slate-100 p-2 text-slate-700">{icon}</div>}
      </div>
    </div>
  )
}
