import React, { useEffect, useState } from 'react'
import { AlertTriangle, Clock, Film, Loader2, Radio, TrendingUp } from 'lucide-react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { getPemsForecast, JobDetailResponse, listPemsDatasets } from '../api/client'
import { CongestionBadge, StatusBadge } from '../components/Badges'

const CORRIDOR_LABELS: Record<string, string> = {
  PEMS03: 'Highway Corridor 03 (Flow Sensor Network)',
  PEMS04: 'Highway Corridor 04 (Bay Area Freeway Network)',
  PEMS07: 'Highway Corridor 07 (Metropolitan Freeway Network)',
  PEMS08: 'Highway Corridor 08 (San Bernardino Freeway Network)',
}

export default function ForecastingPage({ selectedDetail }: { selectedDetail: JobDetailResponse | null }) {
  const [activeTab, setActiveTab] = useState<'corridor' | 'video'>('corridor')

  // Independent Highway Sensor Corridor Forecasting State (5, 10, 15 min)
  const [corridorsMeta, setCorridorsMeta] = useState<any>(null)
  const [corridorId, setCorridorId] = useState('PEMS08')
  const [stationId, setStationId] = useState(0)
  const [corridorData, setCorridorData] = useState<any>(null)
  const [corridorLoading, setCorridorLoading] = useState(false)
  const [corridorError, setCorridorError] = useState<string | null>(null)

  const loadCorridor = async (ds = corridorId, sid = stationId) => {
    setCorridorLoading(true)
    setCorridorError(null)
    try {
      const res = await getPemsForecast(ds, sid, 0, 144)
      setCorridorData(res)
    } catch (err: any) {
      setCorridorError(err?.response?.data?.detail || 'Unable to load corridor forecast.')
    } finally {
      setCorridorLoading(false)
    }
  }

  useEffect(() => {
    listPemsDatasets()
      .then((res) => setCorridorsMeta(res))
      .catch(() => {})
    loadCorridor('PEMS08', 0)
  }, [])

  // Build Corridor Observed (60 min) + Forecast (+5, +10, +15 min) Chart Data
  const win = corridorData?.sample_window
  const slice = corridorData?.slice_evaluation
  const corridorWindowChart: any[] = []
  if (win?.observed_history) {
    win.observed_history.forEach((pt: any) => {
      corridorWindowChart.push({
        label: pt.minutes_offset === 0 ? 'Now' : `${pt.minutes_offset}m`,
        observed: pt.flow,
        predicted: pt.minutes_offset === 0 ? pt.flow : null,
      })
    })
  }
  if (win?.forecast) {
    win.forecast.forEach((pt: any) => {
      corridorWindowChart.push({
        label: `+${pt.horizon_minutes}m`,
        observed: null,
        predicted: pt.predicted_flow,
      })
    })
  }

  const corridor12hChart = slice?.step1_series
    ? slice.step1_series.timestamps_hours
        .filter((_: any, i: number) => i % 2 === 0)
        .map((hr: number, idx: number) => ({
          hour: `${hr.toFixed(1)}h`,
          Actual: slice.step1_series.actual_flow[idx * 2],
          Predicted: slice.step1_series.predicted_flow[idx * 2],
        }))
    : []

  // Uploaded Video-Derived Forecasting Data (Strictly Separate Source)
  const videoResult = selectedDetail?.result
  const vfc = videoResult?.forecast
  const videoChartData: any[] = []
  const videoObserved = vfc?.observed_series || []
  const videoPreds = vfc?.predictions || []
  const videoBoundary = videoObserved.length ? `${videoObserved[videoObserved.length - 1].end_sec}s` : undefined

  videoObserved.forEach((o: any) => {
    videoChartData.push({
      label: `${o.end_sec}s`,
      obsVolume: o.volume_per_min ?? Number((o.total_crossings * (60 / (vfc?.interval_seconds || 2))).toFixed(2)),
      predVolume: null,
      obsActive: Number((o.mean_active_vehicles ?? 0).toFixed(2)),
      predActive: null,
    })
  })
  if (videoChartData.length > 0 && videoPreds.length > 0) {
    const last = videoChartData[videoChartData.length - 1]
    last.predVolume = last.obsVolume
    last.predActive = last.obsActive
  }
  videoPreds.forEach((p: any) => {
    videoChartData.push({
      label: `+${p.horizon_sec}s`,
      obsVolume: null,
      predVolume: p.predicted_volume_per_min,
      obsActive: null,
      predActive: p.predicted_active_vehicles,
    })
  })

  const videoDurationSec = videoResult?.analysis?.video_metadata?.duration_sec ?? 0

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Traffic Forecasting</h1>
          <p className="text-sm text-slate-600">
            View multi-minute highway corridor forecasts (5, 10, and 15 minutes) and separate short-term forecasts derived directly from uploaded videos.
          </p>
        </div>

        {/* Source Switcher — Keeps Highway Sensor Forecasts Strictly Separate from Uploaded Video Forecasts */}
        <div role="tablist" aria-label="Forecast Data Source" className="inline-flex rounded-xl border border-slate-200 bg-white p-1 shadow-sm">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'corridor'}
            onClick={() => setActiveTab('corridor')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'corridor' ? 'bg-slate-900 text-white' : 'text-slate-600 hover:bg-slate-100'
            }`}
          >
            <Radio className="h-3.5 w-3.5" aria-hidden="true" />
            Corridor Sensor Forecast (5–15 min)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'video'}
            onClick={() => setActiveTab('video')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
              activeTab === 'video' ? 'bg-slate-900 text-white' : 'text-slate-600 hover:bg-slate-100'
            }`}
          >
            <Film className="h-3.5 w-3.5" aria-hidden="true" />
            Uploaded Video Forecast
          </button>
        </div>
      </div>

      {/* TAB 1: HIGHWAY CORRIDOR FORECAST (5, 10, 15 MIN) */}
      {activeTab === 'corridor' && (
        <div className="space-y-6">
          {/* Corridor & Station Selector */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-blue-700">Continuous Roadway Sensor Data</p>
              <p className="text-xs text-slate-500">
                5-minute traffic station observations (independent from uploaded video clips)
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                aria-label="Select highway corridor"
                value={corridorId}
                onChange={(e) => {
                  setCorridorId(e.target.value)
                  setStationId(0)
                  loadCorridor(e.target.value, 0)
                }}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800"
              >
                {Object.entries(CORRIDOR_LABELS).map(([k, lbl]) => (
                  <option key={k} value={k}>
                    {lbl}
                  </option>
                ))}
              </select>
              <label className="flex items-center gap-1.5">
                <span className="text-slate-600">Station #</span>
                <input
                  type="number"
                  min={0}
                  max={(corridorsMeta?.datasets?.[corridorId]?.sensors || 170) - 1}
                  value={stationId}
                  onChange={(e) => setStationId(Math.max(0, parseInt(e.target.value, 10) || 0))}
                  className="w-20 rounded-lg border border-slate-300 px-2 py-1.5 font-mono"
                />
              </label>
              <button
                type="button"
                onClick={() => loadCorridor(corridorId, stationId)}
                disabled={corridorLoading}
                className="rounded-lg bg-blue-600 px-3.5 py-1.5 font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
              >
                {corridorLoading ? 'Updating...' : 'Update Forecast'}
              </button>
            </div>
          </div>

          {corridorError && (
            <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
              {corridorError}
            </div>
          )}

          {corridorLoading ? (
            <div className="flex h-48 items-center justify-center rounded-xl border border-slate-200 bg-white text-sm text-slate-500">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Generating corridor traffic forecast...
            </div>
          ) : win ? (
            <>
              {/* Three Supported Horizon Cards: +5, +10, +15 Minutes */}
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {(win.requested_horizons || [])
                  .filter((hz: any) => hz.supported && [5, 10, 15].includes(hz.horizon_minutes))
                  .map((hz: any) => {
                    const perH = slice?.per_horizon_metrics?.[`${hz.horizon_minutes}_min`]
                    return (
                      <div
                        key={hz.horizon_minutes}
                        className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
                      >
                        <div className="flex items-center justify-between">
                          <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-600">
                            <Clock className="h-3.5 w-3.5 text-blue-600" aria-hidden="true" />
                            +{hz.horizon_minutes} Minutes
                          </span>
                          <CongestionBadge level={hz.predicted_congestion} />
                        </div>

                        <div className="mt-3">
                          <p className="font-mono text-2xl font-bold text-slate-900 tabular-nums">
                            {hz.predicted_flow} <span className="text-xs font-normal text-slate-500">veh / 5 min</span>
                          </p>
                          {perH?.lstm && (
                            <p className="mt-2 text-xs text-slate-500">
                              MAE <strong className="font-mono text-slate-800">{perH.lstm.mae}</strong> · RMSE{' '}
                              <strong className="font-mono text-slate-800">{perH.lstm.rmse}</strong>
                              <span className="ml-1.5 text-emerald-700">(Baseline MAE {perH.persistence.mae})</span>
                            </p>
                          )}
                        </div>
                      </div>
                    )
                  })}
              </div>

              {/* Charts: Immediate 5-15m Window + 12h Historical Validation */}
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <div className="mb-3 flex items-center justify-between">
                    <div>
                      <h2 className="text-sm font-bold text-slate-900">Observed (60 min) vs. Forecast (+5, +10, +15 min)</h2>
                      <p className="text-xs text-slate-500">Solid line = observed flow · Dashed line = predicted traffic volume</p>
                    </div>
                    <CongestionBadge level={win.current_congestion} />
                  </div>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={corridorWindowChart} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Legend />
                        <ReferenceLine x="Now" stroke="#64748b" strokeDasharray="4 4" />
                        <Line type="monotone" dataKey="observed" name="Observed Flow" stroke="#0f172a" strokeWidth={2.5} dot={{ r: 3 }} connectNulls={false} />
                        <Line type="monotone" dataKey="predicted" name="Predicted Flow" stroke="#2563eb" strokeWidth={2.5} strokeDasharray="6 4" dot={{ r: 4 }} connectNulls={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                  <h2 className="mb-1 text-sm font-bold text-slate-900">12-Hour Station Flow Trend (Actual vs. Predicted)</h2>
                  <p className="mb-3 text-xs text-slate-500">Station #{stationId} · 5-minute rolling predictions across a 12-hour period</p>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={corridor12hChart}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis dataKey="hour" tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="Actual" stroke="#0f172a" strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="Predicted" stroke="#0284c7" strokeWidth={2} strokeDasharray="5 3" dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </>
          ) : null}
        </div>
      )}

      {/* TAB 2: UPLOADED VIDEO FORECAST (STRICTLY SEPARATE SOURCE) */}
      {activeTab === 'video' && (
        <div className="space-y-6">
          {!videoResult || !vfc ? (
            <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
              <TrendingUp className="mx-auto h-10 w-10 text-slate-400" aria-hidden="true" />
              <h2 className="mt-3 text-base font-bold text-slate-900">No Analyzed Video Selected</h2>
              <p className="mt-1 text-sm text-slate-500">
                Upload and analyze a roadside video on the Video Analysis page to view video-derived traffic projections.
              </p>
            </div>
          ) : (
            <>
              {/* Honest 5 / 10 / 15 Minute Availability Banner for Short Uploaded Videos */}
              <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
                <div className="flex items-start gap-2.5">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
                  <div>
                    <p className="font-bold">5, 10, and 15-Minute Video Forecasts Require Longer Recording History</p>
                    <p className="mt-1 leading-relaxed">
                      The selected video (<strong>{videoResult.video_filename}</strong>) covers{' '}
                      <strong className="font-mono">{videoDurationSec} seconds</strong> of traffic. Multi-minute video forecasts require continuous multi-hour roadside observation history and are not extrapolated from short clips.
                      Use the <strong>Corridor Sensor Forecast</strong> tab for 5, 10, and 15-minute forecasts, or review the immediate short-term video projection below.
                    </p>
                  </div>
                </div>
              </div>

              {!vfc.forecast_available ? (
                <div role="alert" className="rounded-xl border border-amber-300 bg-white p-6 shadow-sm">
                  <div className="flex items-center justify-between">
                    <h2 className="text-sm font-bold text-slate-900">Short-Term Video Forecast Unavailable</h2>
                    <StatusBadge status={vfc.forecast_status} />
                  </div>
                  <p className="mt-2 text-xs text-slate-600">
                    This video is too short to generate a reliable short-term forecast. No predictions were fabricated.
                  </p>
                  <p className="mt-2 text-xs text-slate-500">
                    Observed intervals: <strong>{vfc.observed_intervals_count}</strong> · Required minimum:{' '}
                    <strong>{vfc.required_intervals_count}</strong> intervals (at least 12 seconds of continuous video).
                  </p>
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Current Congestion</p>
                      <div className="mt-2">
                        <CongestionBadge level={vfc.current_congestion?.level} />
                      </div>
                      <p className="mt-1.5 text-xs text-slate-500">From latest observed video intervals</p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Projected Near-Term Congestion</p>
                      <div className="mt-2">
                        <CongestionBadge level={vfc.predicted_congestion?.level} />
                      </div>
                      <p className="mt-1.5 text-xs text-slate-500">Next {vfc.horizon_seconds} seconds projection</p>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Observed Video History</p>
                      <p className="mt-1.5 font-mono text-xl font-bold text-slate-900">{vfc.observed_intervals_count} intervals</p>
                      <p className="mt-1 text-xs text-slate-500">Short-term horizon: +2s, +4s, +6s</p>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                      <h2 className="mb-1 text-sm font-bold text-slate-900">Video Volume: Observed vs. Projected (veh/min)</h2>
                      <p className="mb-4 text-xs text-slate-500">Solid = observed from video · Dashed = short-term projection</p>
                      <div className="h-64">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={videoChartData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                            <YAxis tick={{ fontSize: 11 }} />
                            <Tooltip />
                            <Legend />
                            {videoBoundary && <ReferenceLine x={videoBoundary} stroke="#64748b" strokeDasharray="4 4" />}
                            <Line type="monotone" dataKey="obsVolume" name="Observed Volume/min" stroke="#0f172a" strokeWidth={2.5} dot={{ r: 3 }} connectNulls={false} />
                            <Line type="monotone" dataKey="predVolume" name="Projected Volume/min" stroke="#2563eb" strokeWidth={2.5} strokeDasharray="6 4" dot={{ r: 4 }} connectNulls={false} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                      <h2 className="mb-1 text-sm font-bold text-slate-900">Vehicles in View: Observed vs. Projected</h2>
                      <p className="mb-4 text-xs text-slate-500">Solid = observed active count · Dashed = short-term projection</p>
                      <div className="h-64">
                        <ResponsiveContainer width="100%" height="100%">
                          <LineChart data={videoChartData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                            <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                            <YAxis tick={{ fontSize: 11 }} />
                            <Tooltip />
                            <Legend />
                            {videoBoundary && <ReferenceLine x={videoBoundary} stroke="#64748b" strokeDasharray="4 4" />}
                            <Line type="monotone" dataKey="obsActive" name="Observed Vehicles" stroke="#334155" strokeWidth={2.5} dot={{ r: 3 }} connectNulls={false} />
                            <Line type="monotone" dataKey="predActive" name="Projected Vehicles" stroke="#0284c7" strokeWidth={2.5} strokeDasharray="6 4" dot={{ r: 4 }} connectNulls={false} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      )}
    </div>
  )
}
