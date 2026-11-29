import React, { useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Download,
  Film,
  Loader2,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Upload,
} from 'lucide-react'
import {
  annotatedVideoUrl,
  artifactDownloadUrl,
  createJob,
  JobDetailResponse,
  JobState,
  listVideos,
  uploadedVideoUrl,
  uploadVideoFile,
  VideoRecord,
} from '../api/client'
import { CongestionBadge, StatusBadge } from '../components/Badges'

interface Props {
  selectedDetail: JobDetailResponse | null
  refreshingJob: boolean
  historyVersion: number
  onJobCreated: (job: JobState) => void
  onRefreshJob: () => void
}

export default function VideoAnalysisPage({
  selectedDetail,
  refreshingJob,
  historyVersion,
  onJobCreated,
  onRefreshJob,
}: Props) {
  const [videos, setVideos] = useState<VideoRecord[]>([])
  const [selectedVideo, setSelectedVideo] = useState<VideoRecord | null>(null)
  const [dragActive, setDragActive] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadPct, setUploadPct] = useState(0)
  const [uploadingName, setUploadingName] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)

  // Clean user-facing counting & orientation controls
  const [lineOrientation, setLineOrientation] = useState<'auto' | 'horizontal' | 'vertical'>('auto')
  const [linePositionRatio, setLinePositionRatio] = useState(0.58)
  const [confThreshold, setConfThreshold] = useState(0.25)
  const [intervalSeconds, setIntervalSeconds] = useState(2.0)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    listVideos()
      .then((vRes) => {
        const list = vRes.videos || []
        setVideos(list)
        setSelectedVideo((prev) => {
          if (prev && list.some((v) => v.video_id === prev.video_id)) {
            return prev
          }
          return list[0] || null
        })
      })
      .catch(() => {})
  }, [historyVersion])

  const handleFileUpload = async (file: File) => {
    setErrorMsg(null)
    setUploading(true)
    setUploadPct(0)
    setUploadingName(file.name)
    try {
      const rec = await uploadVideoFile(file, setUploadPct)
      setVideos((prev) => [rec, ...prev])
      setSelectedVideo(rec)
    } catch (err: any) {
      setErrorMsg(err?.response?.data?.detail || err.message || 'Video upload failed. Please choose a valid MP4 or AVI video.')
    } finally {
      setUploading(false)
      setUploadingName(null)
    }
  }

  const handleAnalyze = async () => {
    if (!selectedVideo) return
    setErrorMsg(null)
    setSubmitting(true)
    try {
      const job = await createJob({
        video_id: selectedVideo.video_id,
        line_orientation: lineOrientation,
        line_position_ratio: linePositionRatio,
        line_y_ratio: linePositionRatio,
        line_x1_ratio: 0.0,
        line_x2_ratio: 1.0,
        conf_threshold: confThreshold,
        interval_seconds: intervalSeconds,
      })
      onJobCreated(job)
    } catch (err: any) {
      setErrorMsg(err?.response?.data?.detail || err.message || 'Unable to start video processing.')
    } finally {
      setSubmitting(false)
    }
  }

  const activeJob = selectedDetail?.job
  const activeResult = selectedDetail?.result
  const orientationInfo = activeResult?.analysis?.counting_summary?.orientation_analysis

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Video Analysis</h1>
        <p className="text-sm text-slate-600">
          Upload a roadside traffic video (MP4 or AVI), configure the counting line, and review vehicle counts and annotated playback.
        </p>
      </div>

      {errorMsg && (
        <div role="alert" className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
          <div>
            <p className="font-semibold">Unable to Process Video</p>
            <p className="mt-0.5 text-xs">{errorMsg}</p>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Column: Upload & Counting Controls */}
        <div className="space-y-5 lg:col-span-5">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <h2 className="mb-3 text-sm font-bold text-slate-900">1. Upload Traffic Video</h2>
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setDragActive(true)
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDragActive(false)
                const file = e.dataTransfer.files?.[0]
                if (file) handleFileUpload(file)
              }}
              className={`flex flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition-colors ${
                dragActive ? 'border-blue-600 bg-blue-50' : 'border-slate-300 bg-slate-50/70'
              }`}
            >
              <Upload className="h-8 w-8 text-blue-600" aria-hidden="true" />
              <p className="mt-2 text-sm font-semibold text-slate-800">
                Drag and drop an MP4 or AVI file here
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Supported formats: .mp4 and .avi
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".mp4,.avi,video/mp4,video/x-msvideo"
                className="sr-only"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleFileUpload(f)
                }}
              />
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="mt-3 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
              >
                {uploading ? `Uploading (${uploadPct}%)...` : 'Choose Video File'}
              </button>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-blue-600" aria-hidden="true" />
              <h2 className="text-sm font-bold text-slate-900">2. Counting Line & Analysis Options</h2>
            </div>

            <div className="space-y-3.5 text-xs">
              <div>
                <label htmlFor="video-select" className="block font-semibold text-slate-700">
                  Selected Video
                </label>
                <select
                  id="video-select"
                  value={selectedVideo?.video_id || ''}
                  onChange={(e) => {
                    const found = videos.find((v) => v.video_id === e.target.value) || null
                    setSelectedVideo(found)
                  }}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-800"
                >
                  <option value="">— Upload or choose a video —</option>
                  {videos.map((v) => (
                    <option key={v.video_id} value={v.video_id}>
                      {v.filename} ({v.duration_sec}s)
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label htmlFor="orientation-select" className="block font-semibold text-slate-700">
                  Counting Line Orientation
                </label>
                <select
                  id="orientation-select"
                  value={lineOrientation}
                  onChange={(e) => setLineOrientation(e.target.value as 'auto' | 'horizontal' | 'vertical')}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-800"
                >
                  <option value="auto">Auto-Detect from Traffic Movement</option>
                  <option value="horizontal">Horizontal Line (for Vertical Up/Down Traffic)</option>
                  <option value="vertical">Vertical Line (for Horizontal Left/Right Traffic)</option>
                </select>
                <p className="mt-1 text-[11px] text-slate-500">
                  The counting line extends across the full frame. Choose manual orientation if traffic moves diagonally.
                </p>
              </div>

              <div>
                <label htmlFor="line-pos-range" className="flex justify-between font-semibold text-slate-700">
                  <span>
                    {lineOrientation === 'vertical' ? 'Vertical Line X-Position' : 'Counting Line Position'}
                  </span>
                  <span className="font-mono text-blue-700">{Math.round(linePositionRatio * 100)}%</span>
                </label>
                <input
                  id="line-pos-range"
                  type="range"
                  min={0.15}
                  max={0.85}
                  step={0.05}
                  value={linePositionRatio}
                  onChange={(e) => setLinePositionRatio(parseFloat(e.target.value))}
                  className="mt-1 w-full accent-blue-600"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label htmlFor="conf-range" className="flex justify-between font-semibold text-slate-700">
                    <span>Detection Sensitivity</span>
                    <span className="font-mono text-blue-700">{confThreshold.toFixed(2)}</span>
                  </label>
                  <input
                    id="conf-range"
                    type="range"
                    min={0.15}
                    max={0.60}
                    step={0.05}
                    value={confThreshold}
                    onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                    className="mt-1 w-full accent-blue-600"
                  />
                </div>
                <div>
                  <label htmlFor="iv-sec" className="block font-semibold text-slate-700">
                    Counting Interval
                  </label>
                  <select
                    id="iv-sec"
                    value={intervalSeconds}
                    onChange={(e) => setIntervalSeconds(parseFloat(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 font-mono"
                  >
                    <option value={2}>2 seconds</option>
                    <option value={5}>5 seconds</option>
                    <option value={10}>10 seconds</option>
                  </select>
                </div>
              </div>

              <button
                type="button"
                disabled={!selectedVideo || submitting || uploading}
                onClick={handleAnalyze}
                className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    Starting Analysis...
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" aria-hidden="true" />
                    Analyze Video
                  </>
                )}
              </button>
            </div>
          </div>
        </div>

        {/* Right Column: Active Job Card (with Refresh Button Inside Upper-Right) & Annotated Player */}
        <div className="space-y-5 lg:col-span-7">
          {/* Uploading state card during upload */}
          {uploading && (
            <div className="rounded-xl border border-blue-200 bg-white p-5 shadow-sm">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <p className="text-xs font-semibold uppercase tracking-wider text-blue-600">Uploading Video</p>
                  <p className="text-sm font-bold text-slate-900">{uploadingName}</p>
                </div>
                <span className="inline-flex items-center gap-1.5 rounded-md border border-blue-200 bg-blue-50 px-2.5 py-1 text-xs font-semibold text-blue-700">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  Uploading {uploadPct}%
                </span>
              </div>
              <div className="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div className="h-full bg-blue-600 transition-all duration-200" style={{ width: `${uploadPct}%` }} />
              </div>
            </div>
          )}

          {/* Active Job Status Card — Refresh Button Placed Inside Upper-Right Beside Heading/Status */}
          {!uploading && activeJob && (
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">Active Job</p>
                  <p className="truncate text-sm font-bold text-slate-900" title={activeJob.video_filename}>
                    {activeJob.video_filename}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <StatusBadge status={activeJob.status} />
                  <button
                    type="button"
                    onClick={onRefreshJob}
                    disabled={refreshingJob}
                    title="Refresh job status and results"
                    aria-label="Refresh active job status"
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-60"
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${refreshingJob ? 'animate-spin' : ''}`} aria-hidden="true" />
                    <span>{refreshingJob ? 'Refreshing' : 'Refresh'}</span>
                  </button>
                </div>
              </div>

              <div className="mt-3">
                <div className="mb-1 flex justify-between text-xs text-slate-600">
                  <span>
                    Progress: <strong className="font-mono">{activeJob.frames_processed}</strong> /{' '}
                    <strong className="font-mono">{activeJob.total_frames}</strong> frames
                  </span>
                  <span className="font-mono font-semibold">{activeJob.progress_pct.toFixed(1)}%</span>
                </div>
                <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className={`h-full transition-all duration-300 ${
                      activeJob.status === 'failed'
                        ? 'bg-rose-500'
                        : activeJob.status === 'completed'
                        ? 'bg-emerald-500'
                        : 'bg-blue-600'
                    }`}
                    style={{ width: `${activeJob.progress_pct}%` }}
                  />
                </div>
              </div>

              {activeJob.error && (
                <p className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700">{activeJob.error}</p>
              )}

              {orientationInfo?.uncertain && (
                <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-900">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
                  <p>{orientationInfo.note}</p>
                </div>
              )}

              {activeJob.summary && (
                <div className="mt-4 grid grid-cols-2 gap-3 rounded-lg bg-slate-50 p-3 text-xs sm:grid-cols-4">
                  <div>
                    <p className="text-slate-500">Vehicles Crossed</p>
                    <p className="font-mono text-base font-bold text-slate-900">{activeJob.summary.total_crossings}</p>
                  </div>
                  <div>
                    <p className="text-slate-500">Unique Vehicles</p>
                    <p className="font-mono text-base font-bold text-slate-900">{activeJob.summary.unique_tracked_vehicles}</p>
                  </div>
                  <div>
                    <p className="text-slate-500">Volume</p>
                    <p className="font-mono text-sm font-bold text-slate-900">
                      {activeJob.summary.overall_volume_per_min} / min
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-500">Congestion</p>
                    <div className="mt-0.5">
                      <CongestionBadge level={activeJob.summary.current_congestion} />
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Video Player Card */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Film className="h-4 w-4 text-blue-600" aria-hidden="true" />
                <h2 className="text-sm font-bold text-slate-900">
                  {activeJob?.status === 'completed' ? 'Annotated Traffic Video' : 'Video Preview'}
                </h2>
              </div>
              {activeJob?.status === 'completed' && (
                <div className="flex flex-wrap gap-2">
                  <a
                    href={annotatedVideoUrl(activeJob.job_id)}
                    download
                    className="inline-flex items-center gap-1 rounded-md bg-blue-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-700"
                  >
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    Download Video
                  </a>
                  <a
                    href={artifactDownloadUrl(activeJob.job_id, 'intervals_csv')}
                    download
                    className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    Intervals CSV
                  </a>
                  <a
                    href={artifactDownloadUrl(activeJob.job_id, 'events_csv')}
                    download
                    className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    Events CSV
                  </a>
                </div>
              )}
            </div>

            {activeJob?.status === 'completed' ? (
              <div className="space-y-2">
                <video
                  key={activeJob.job_id}
                  controls
                  className="aspect-video w-full rounded-lg bg-slate-950"
                  src={annotatedVideoUrl(activeJob.job_id)}
                />
                <p className="inline-flex items-center gap-1.5 text-xs text-emerald-700">
                  <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Showing tracked vehicles, labels, persistent IDs, and the full-frame counting line.
                </p>
              </div>
            ) : selectedVideo ? (
              selectedVideo.filename.toLowerCase().endsWith('.mp4') ? (
                <video
                  key={selectedVideo.video_id}
                  controls
                  className="aspect-video w-full rounded-lg bg-slate-950"
                  src={uploadedVideoUrl(selectedVideo.video_id)}
                />
              ) : (
                <div className="flex aspect-video flex-col items-center justify-center rounded-lg bg-slate-900 p-6 text-center text-slate-300">
                  <Film className="h-10 w-10 text-blue-400" aria-hidden="true" />
                  <p className="mt-2 text-sm font-semibold text-white">{selectedVideo.filename}</p>
                  <p className="mt-1 text-xs text-slate-400">
                    Duration: {selectedVideo.duration_sec}s · Ready for analysis
                  </p>
                  <p className="mt-2 text-xs text-slate-300">
                    Click Analyze Video to process and generate an annotated playback video.
                  </p>
                </div>
              )
            ) : (
              <div className="flex aspect-video items-center justify-center rounded-lg bg-slate-100 text-sm text-slate-500">
                Upload a video on the left to preview and start analysis.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
