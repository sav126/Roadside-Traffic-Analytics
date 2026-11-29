import React from 'react'
import { BarChart3, Compass, Layers } from 'lucide-react'
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { JobDetailResponse } from '../api/client'
import { CongestionBadge } from '../components/Badges'

export default function AnalyticsPage({ selectedDetail }: { selectedDetail: JobDetailResponse | null }) {
  const result = selectedDetail?.result
  if (!result) {
    return (
      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
        <BarChart3 className="mx-auto h-10 w-10 text-slate-400" aria-hidden="true" />
        <h1 className="mt-3 text-lg font-bold text-slate-900">Traffic Analytics</h1>
        <p className="mt-1 text-sm text-slate-500">
          Analyze or select a completed video to inspect traffic volume by interval, vehicle classes, travel directions, and congestion trends.
        </p>
      </div>
    )
  }

  const intervals = result.analysis.intervals || []
  const obsCong = result.forecast?.congestion_analysis?.observed?.per_interval || []
  const perspective = result.analysis.perspective_analysis
  const cs = result.analysis.counting_summary
  const posLabel = cs?.line_config?.direction_pos_label || 'down'
  const negLabel = cs?.line_config?.direction_neg_label || 'up'

  const chartData = intervals.map((iv: any, idx: number) => ({
    label: `${iv.start_sec}s`,
    crossings: iv.total_crossings,
    volume_per_min: iv.volume_per_min,
    active_vehicles: Number(iv.mean_active_vehicles?.toFixed(2) ?? 0),
    occupancy_pct: Number(((iv.mean_bbox_occupancy ?? 0) * 100).toFixed(1)),
    car: iv.car_crossings,
    van: iv.van_crossings,
    bus: iv.bus_crossings,
    others: iv.others_crossings,
    dirPos: iv.dir_down_crossings,
    dirNeg: iv.dir_up_crossings,
    congestion: obsCong[idx]?.level || 'Low',
  }))

  const totalZoneDets =
    (perspective?.zones?.far?.detection_instances ?? 0) +
    (perspective?.zones?.mid?.detection_instances ?? 0) +
    (perspective?.zones?.near?.detection_instances ?? 0)

  const zoneData = [
    { key: 'far', title: 'Far Roadway', count: perspective?.zones?.far?.detection_instances ?? 0 },
    { key: 'mid', title: 'Mid Roadway', count: perspective?.zones?.mid?.detection_instances ?? 0 },
    { key: 'near', title: 'Near Roadway', count: perspective?.zones?.near?.detection_instances ?? 0 },
  ]

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Traffic Analytics</h1>
          <p className="text-sm text-slate-600">
            Observed volume, vehicle classes, travel directions, and congestion trends for{' '}
            <span className="font-semibold text-slate-800">{result.video_filename}</span>.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-500">Current Congestion:</span>
          <CongestionBadge level={result.forecast?.current_congestion?.level} />
        </div>
      </div>

      {/* Traffic Volume & Active Vehicles */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h2 className="mb-1 text-sm font-bold text-slate-900">
          Traffic Volume (veh/min) & Simultaneous Vehicles per {cs.interval_seconds}s Interval
        </h2>
        <p className="mb-4 text-xs text-slate-500">
          Bars show crossing volume rate per minute; the line tracks average vehicles visible simultaneously on the roadway.
        </p>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 8, right: 20, left: 0, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#475569' }} />
              <YAxis yAxisId="left" tick={{ fontSize: 11, fill: '#475569' }} />
              <YAxis yAxisId="right" orientation="right" tick={{ fontSize: 11, fill: '#0284c7' }} />
              <Tooltip />
              <Legend />
              <Bar yAxisId="left" dataKey="volume_per_min" name="Volume (veh/min)" fill="#1e3a8a" radius={[4, 4, 0, 0]} />
              <Line
                yAxisId="right"
                type="monotone"
                dataKey="active_vehicles"
                name="Avg. Vehicles in View"
                stroke="#0284c7"
                strokeWidth={2.5}
                dot={{ r: 3 }}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Stacked Class-Wise Counts */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-3 text-sm font-bold text-slate-900">Vehicle Classes Over Time</h2>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="car" stackId="a" fill="#2563eb" name="Car" />
                <Bar dataKey="van" stackId="a" fill="#16a34a" name="Van" />
                <Bar dataKey="bus" stackId="a" fill="#ea580c" name="Bus" />
                <Bar dataKey="others" stackId="a" fill="#9333ea" name="Other" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Directional Flow & Road Occupancy */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center gap-2">
            <Compass className="h-4 w-4 text-blue-600" aria-hidden="true" />
            <h2 className="text-sm font-bold text-slate-900">Directional Flow & Road Occupancy (%)</h2>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis yAxisId="left" allowDecimals={false} tick={{ fontSize: 11 }} />
                <YAxis yAxisId="right" orientation="right" unit="%" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar yAxisId="left" dataKey="dirPos" fill="#0f172a" name={`Direction: ${posLabel}`} />
                <Bar yAxisId="left" dataKey="dirNeg" fill="#64748b" name={`Direction: ${negLabel}`} />
                <Area
                  yAxisId="right"
                  type="monotone"
                  dataKey="occupancy_pct"
                  name="Road Occupancy %"
                  fill="#bae6fd"
                  stroke="#0284c7"
                  fillOpacity={0.35}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Roadway Zone Distribution & Congestion Timeline */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-4">
          <div className="mb-3 flex items-center gap-2">
            <Layers className="h-4 w-4 text-blue-600" aria-hidden="true" />
            <h2 className="text-sm font-bold text-slate-900">Roadway Activity by Depth</h2>
          </div>
          <div className="space-y-3">
            {zoneData.map((z) => {
              const pct = totalZoneDets > 0 ? Math.round((100 * z.count) / totalZoneDets) : 0
              return (
                <div key={z.key} className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-slate-800">{z.title}</span>
                    <span className="font-mono font-semibold text-blue-700">{pct}%</span>
                  </div>
                  <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-200">
                    <div className="h-full bg-blue-600" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-8">
          <h2 id="cong-trend-heading" className="mb-3 text-sm font-bold text-slate-900">
            Interval Congestion Timeline ({chartData.length} Intervals)
          </h2>
          <div tabIndex={0} role="region" aria-labelledby="cong-trend-heading" className="table-wrapper">
            <table className="text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2 font-semibold">Time</th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2 font-semibold">Vehicles</th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2 font-semibold">Vol / min</th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2 font-semibold">In View</th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2 font-semibold">Occupancy</th>
                  <th scope="col" className="border-b border-slate-200 px-3 py-2 font-semibold">Congestion</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {chartData.map((row: any, i: number) => (
                  <tr key={i} className="hover:bg-slate-50">
                    <th scope="row" className="px-3 py-2 font-mono font-medium text-slate-800">{row.label}</th>
                    <td className="px-3 py-2 font-mono tabular-nums">{row.crossings}</td>
                    <td className="px-3 py-2 font-mono tabular-nums">{row.volume_per_min}</td>
                    <td className="px-3 py-2 font-mono tabular-nums">{row.active_vehicles}</td>
                    <td className="px-3 py-2 font-mono tabular-nums">{row.occupancy_pct}%</td>
                    <td className="px-3 py-2"><CongestionBadge level={row.congestion} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}
