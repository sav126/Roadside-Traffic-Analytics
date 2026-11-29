import React from 'react'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Car,
  Compass,
  Gauge,
  PlayCircle,
  RefreshCw,
  Trash2,
  TrendingUp,
  Users,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { JobDetailResponse, JobState } from '../api/client'
import { CongestionBadge, KpiCard, StatusBadge } from '../components/Badges'

interface Props {
  jobs: JobState[]
  selectedJobId: string | null
  selectedDetail: JobDetailResponse | null
  refreshing: boolean
  onSelectJob: (jobId: string) => void
  onNavigate: (page: string) => void
  onRefresh: () => void
  onRetryJob: (jobId: string) => void
  onRequestDelete: (job: JobState) => void
}

const CLASS_COLORS: Record<string, string> = {
  car: '#2563eb',
  van: '#16a34a',
  bus: '#ea580c',
  others: '#9333ea',
}

export default function DashboardPage({
  jobs,
  selectedJobId,
  selectedDetail,
  refreshing,
  onSelectJob,
  onNavigate,
  onRefresh,
  onRetryJob,
  onRequestDelete,
}: Props) {
  const result = selectedDetail?.result
  const cs = result?.analysis?.counting_summary
  const fc = result?.forecast

  const classData = cs
    ? [
        { name: 'Car', key: 'car', count: cs.class_counts?.car ?? 0 },
        { name: 'Van', key: 'van', count: cs.class_counts?.van ?? 0 },
        { name: 'Bus', key: 'bus', count: cs.class_counts?.bus ?? 0 },
        { name: 'Other', key: 'others', count: cs.class_counts?.others ?? 0 },
      ]
    : []

  const dirEntries = cs?.direction_counts ? Object.entries(cs.direction_counts) : []

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Traffic Operations Dashboard</h1>
          <p className="text-sm text-slate-600">
            Overview of vehicle counts, traffic volume, directional flow, and congestion status from analyzed videos.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onRefresh}
            disabled={refreshing}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`} aria-hidden="true" />
            {refreshing ? 'Refreshing...' : 'Refresh'}
          </button>
          <button
            type="button"
            onClick={() => onNavigate('video')}
            className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700"
          >
            <PlayCircle className="h-4 w-4" aria-hidden="true" />
            Analyze Video
          </button>
        </div>
      </div>

      {/* Primary KPI Grid */}
      {result && cs ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          <KpiCard
            title="Total Vehicles Counted"
            value={cs.total_crossings}
            subtitle={`Observed across ${result.analysis.video_metadata.duration_sec}s of video`}
            icon={<Car className="h-5 w-5" aria-hidden="true" />}
            accent="blue"
          />
          <KpiCard
            title="Unique Tracked Vehicles"
            value={cs.unique_tracked_vehicles}
            subtitle={`Avg. ${cs.mean_active_vehicles_overall.toFixed(1)} vehicles in view`}
            icon={<Users className="h-5 w-5" aria-hidden="true" />}
            accent="navy"
          />
          <KpiCard
            title="Traffic Volume"
            value={`${cs.overall_volume_per_min} / min`}
            subtitle={`Measured in ${cs.interval_seconds}s intervals`}
            icon={<Activity className="h-5 w-5" aria-hidden="true" />}
            accent="emerald"
          />
          <KpiCard
            title="Congestion Level"
            value={
              <div className="flex flex-wrap items-center gap-2 pt-0.5">
                <CongestionBadge level={fc?.current_congestion?.level} />
                {fc?.forecast_available && (
                  <>
                    <span className="text-xs font-normal text-slate-400">→</span>
                    <CongestionBadge level={fc?.predicted_congestion?.level} />
                  </>
                )}
              </div>
            }
            subtitle={
              fc?.forecast_available
                ? 'Current status → near-term outlook'
                : 'Current observed road congestion'
            }
            icon={<TrendingUp className="h-5 w-5" aria-hidden="true" />}
            accent="amber"
          />
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center">
          <Gauge className="mx-auto h-10 w-10 text-slate-400" aria-hidden="true" />
          <h2 className="mt-3 text-base font-semibold text-slate-800">No Analyzed Video Selected</h2>
          <p className="mx-auto mt-1 max-w-md text-sm text-slate-500">
            Upload a roadside MP4 or AVI video on the Video Analysis page to measure vehicle counts, traffic volume, and congestion trends.
          </p>
          <button
            type="button"
            onClick={() => onNavigate('video')}
            className="mt-4 inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700"
          >
            <PlayCircle className="h-4 w-4" aria-hidden="true" />
            Upload & Analyze Video
          </button>
        </div>
      )}

      {/* Analytical Overview Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-bold text-slate-900">Vehicle Type Breakdown</h2>
              <p className="text-xs text-slate-500">
                {result ? `Video: ${result.video_filename}` : 'Upload and analyze a video to view counts by vehicle type'}
              </p>
            </div>
            {result && (
              <button
                type="button"
                onClick={() => onNavigate('analytics')}
                className="inline-flex items-center gap-1 text-xs font-semibold text-blue-600 hover:text-blue-700"
              >
                Detailed Analytics <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
          </div>
          {classData.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={classData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fill: '#334155', fontSize: 12 }} />
                  <YAxis allowDecimals={false} tick={{ fill: '#334155', fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="count" name="Vehicles" radius={[6, 6, 0, 0]}>
                    {classData.map((entry) => (
                      <Cell key={entry.key} fill={CLASS_COLORS[entry.key] || '#2563eb'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex h-64 items-center justify-center rounded-lg bg-slate-50 text-sm text-slate-500">
              No completed video data yet.
            </div>
          )}
        </div>

        {/* Traffic Direction & Flow Summary Card */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-4 flex items-center gap-2">
            <Compass className="h-4 w-4 text-blue-600" aria-hidden="true" />
            <h2 className="text-sm font-bold text-slate-900">Traffic Flow Summary</h2>
          </div>

          {result && cs ? (
            <div className="space-y-3 text-xs">
              <div className="rounded-lg bg-slate-50 p-3 space-y-2">
                <div className="flex justify-between">
                  <span className="text-slate-500">Counting Line</span>
                  <span className="font-semibold capitalize text-slate-800">
                    {cs.line_config?.orientation || 'horizontal'}
                  </span>
                </div>
                {dirEntries.map(([dirName, count]) => (
                  <div key={dirName} className="flex justify-between">
                    <span className="capitalize text-slate-500">Direction ({dirName.replace(/_/g, ' ')})</span>
                    <span className="font-mono font-semibold text-slate-900">{String(count)}</span>
                  </div>
                ))}
                <div className="flex justify-between">
                  <span className="text-slate-500">Avg. Road Occupancy</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {((cs.mean_bbox_occupancy_overall ?? 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Video Duration</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {result.analysis.video_metadata.duration_sec}s
                  </span>
                </div>
              </div>

              <div className="rounded-lg border border-blue-100 bg-blue-50/60 p-3">
                <p className="font-semibold text-blue-900">Traffic Forecasting</p>
                <p className="mt-1 text-blue-800">
                  View 5, 10, and 15-minute corridor traffic forecasts alongside video trend projections.
                </p>
                <button
                  type="button"
                  onClick={() => onNavigate('forecasting')}
                  className="mt-2 inline-flex items-center gap-1 text-xs font-semibold text-blue-700 hover:underline"
                >
                  Open Forecasting <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
            </div>
          ) : (
            <p className="rounded-lg bg-slate-50 p-4 text-xs text-slate-500">
              Direction splits, road occupancy, and congestion summaries appear here once a video is analyzed.
            </p>
          )}
        </div>
      </div>

      {/* Recent Video Analyses Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center justify-between">
          <h2 id="jobs-table-heading" className="text-sm font-bold text-slate-900">
            Recent Video Analyses ({jobs.length})
          </h2>
          <span className="text-xs text-slate-500">Select any completed video to view its analytics and forecast</span>
        </div>

        <div tabIndex={0} role="region" aria-labelledby="jobs-table-heading" className="table-wrapper">
          <table className="text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 font-semibold">Video File</th>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 font-semibold">Status</th>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 font-semibold">Vehicles</th>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 font-semibold">Volume / min</th>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 font-semibold">Congestion</th>
                <th scope="col" className="border-b border-slate-200 px-3 py-2.5 font-semibold">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {jobs.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-3 py-6 text-center text-slate-500">
                    No videos analyzed yet.
                  </td>
                </tr>
              ) : (
                jobs.map((j) => (
                  <tr
                    key={j.job_id}
                    className={`hover:bg-blue-50/40 ${selectedJobId === j.job_id ? 'bg-blue-50/70' : ''}`}
                  >
                    <th scope="row" className="max-w-[240px] truncate px-3 py-2.5 font-medium text-slate-800" title={j.video_filename}>
                      {j.video_filename}
                    </th>
                    <td className="px-3 py-2.5">
                      <StatusBadge status={j.status} />
                    </td>
                    <td className="px-3 py-2.5 font-mono tabular-nums text-slate-800">
                      {j.summary ? j.summary.total_crossings : `${j.progress_pct.toFixed(0)}%`}
                    </td>
                    <td className="px-3 py-2.5 font-mono tabular-nums text-slate-800">
                      {j.summary ? j.summary.overall_volume_per_min : '—'}
                    </td>
                    <td className="px-3 py-2.5">
                      <CongestionBadge level={j.summary?.current_congestion} />
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          {j.status === 'completed' ? (
                            <button
                              type="button"
                              onClick={() => onSelectJob(j.job_id)}
                              className="rounded bg-slate-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-blue-700"
                            >
                              {selectedJobId === j.job_id ? 'Selected' : 'View'}
                            </button>
                          ) : j.status === 'interrupted' || j.status === 'failed' ? (
                            <button
                              type="button"
                              onClick={() => onRetryJob(j.job_id)}
                              className="inline-flex items-center gap-1 rounded bg-amber-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-amber-700"
                            >
                              <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                              Retry
                            </button>
                          ) : (
                            <span className="text-slate-400">Processing...</span>
                          )}
                        </div>
                        <button
                          type="button"
                          aria-label={`Delete ${j.video_filename} (${j.status})`}
                          title={
                            j.status === 'running' || j.status === 'queued'
                              ? 'Wait for processing to finish before deleting'
                              : `Delete ${j.video_filename}`
                          }
                          onClick={() => onRequestDelete(j)}
                          className="inline-flex h-6 w-6 items-center justify-center rounded-md text-slate-400 transition-colors hover:bg-rose-50 hover:text-rose-600 focus-visible:bg-rose-50 focus-visible:text-rose-600"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
