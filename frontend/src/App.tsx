import React, { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  AlertCircle,
  BarChart3,
  CheckCircle2,
  Film,
  LayoutDashboard,
  Menu,
  TrendingUp,
  X,
} from 'lucide-react'
import {
  deleteJob,
  getJobDetail,
  JobDetailResponse,
  JobState,
  listJobs,
  retryJob,
} from './api/client'
import ActiveVideoSelector from './components/ActiveVideoSelector'
import DeleteConfirmDialog from './components/DeleteConfirmDialog'
import DashboardPage from './pages/DashboardPage'
import VideoAnalysisPage from './pages/VideoAnalysisPage'
import AnalyticsPage from './pages/AnalyticsPage'
import ForecastingPage from './pages/ForecastingPage'

type PageId = 'dashboard' | 'video' | 'analytics' | 'forecasting'

const NAV_ITEMS: { id: PageId; label: string; icon: React.ComponentType<any> }[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'video', label: 'Video Analysis', icon: Film },
  { id: 'analytics', label: 'Traffic Analytics', icon: BarChart3 },
  { id: 'forecasting', label: 'Forecasting', icon: TrendingUp },
]

function readInitialPage(): PageId {
  const params = new URLSearchParams(window.location.search)
  const p = (params.get('page') || '').toLowerCase()
  if (p === 'dashboard' || p === 'video' || p === 'analytics' || p === 'forecasting') {
    return p
  }
  return 'dashboard'
}

export default function App() {
  const [page, setPage] = useState<PageId>(readInitialPage)
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [jobs, setJobs] = useState<JobState[]>([])
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null)
  const [selectedDetail, setSelectedDetail] = useState<JobDetailResponse | null>(null)
  const [serviceError, setServiceError] = useState(false)
  const [refreshingDashboard, setRefreshingDashboard] = useState(false)
  const [refreshingJob, setRefreshingJob] = useState(false)
  const [pendingDeleteJob, setPendingDeleteJob] = useState<JobState | null>(null)
  const [deletingJob, setDeletingJob] = useState(false)
  const [deleteFeedback, setDeleteFeedback] = useState<{ type: 'success' | 'error'; text: string } | null>(null)
  const [historyVersion, setHistoryVersion] = useState(0)

  const navigate = (next: PageId) => {
    setPage(next)
    setMobileMenuOpen(false)
    const url = new URL(window.location.href)
    url.searchParams.set('page', next)
    window.history.replaceState({}, '', url.toString())
  }

  const refreshJobs = useCallback(async () => {
    setRefreshingDashboard(true)
    try {
      const jRes = await listJobs()
      const list = jRes.jobs || []
      setJobs(list)
      setServiceError(false)
      if (!selectedJobId && list.length > 0) {
        const preferred = list.find((j) => j.status === 'completed') || list[0]
        setSelectedJobId(preferred.job_id)
      }
    } catch {
      setServiceError(true)
    } finally {
      setRefreshingDashboard(false)
    }
  }, [selectedJobId])

  const refreshActiveJob = useCallback(async () => {
    if (!selectedJobId) return
    setRefreshingJob(true)
    try {
      const [det, jRes] = await Promise.all([getJobDetail(selectedJobId), listJobs()])
      setSelectedDetail(det)
      setJobs(jRes.jobs || [])
      setServiceError(false)
    } catch {
      setServiceError(true)
    } finally {
      setRefreshingJob(false)
    }
  }, [selectedJobId])

  useEffect(() => {
    refreshJobs()
  }, [refreshJobs])

  // Load detail for selected job and gently poll only while processing
  useEffect(() => {
    if (!selectedJobId) {
      setSelectedDetail(null)
      return
    }
    let cancelled = false
    let timer: number | undefined

    const fetchDetail = async () => {
      try {
        const det = await getJobDetail(selectedJobId)
        if (cancelled) return
        setSelectedDetail(det)
        setServiceError(false)
        if (det.job.status === 'queued' || det.job.status === 'running') {
          timer = window.setTimeout(fetchDetail, 1200)
        } else {
          listJobs().then((r) => !cancelled && setJobs(r.jobs || [])).catch(() => {})
        }
      } catch {
        // transient fetch failure handled silently during background poll
      }
    }

    fetchDetail()
    return () => {
      cancelled = true
      if (timer) window.clearTimeout(timer)
    }
  }, [selectedJobId])

  const handleJobCreated = (job: JobState) => {
    setJobs((prev) => [job, ...prev])
    setSelectedJobId(job.job_id)
  }

  const handleRetryJob = async (jobId: string) => {
    try {
      const updated = await retryJob(jobId)
      setJobs((prev) => prev.map((j) => (j.job_id === jobId ? updated : j)))
      setSelectedJobId(jobId)
    } catch {
      setServiceError(true)
    }
  }

  const handleConfirmDeleteJob = async (job: JobState) => {
    setDeletingJob(true)
    setDeleteFeedback(null)
    try {
      const res = await deleteJob(job.job_id)
      // Remove from visible list ONLY after backend confirms successful deletion
      const fresh = await listJobs()
      const updatedList = fresh.jobs || []
      setJobs(updatedList)
      setHistoryVersion((v) => v + 1)
      if (selectedJobId === job.job_id) {
        const nextJob = updatedList.find((j) => j.status === 'completed') || updatedList[0] || null
        setSelectedJobId(nextJob ? nextJob.job_id : null)
        if (!nextJob) {
          setSelectedDetail(null)
        }
      }
      setPendingDeleteJob(null)
      setDeleteFeedback({
        type: 'success',
        text: res.message || `Deleted '${job.video_filename}' and its associated results.`,
      })
    } catch (err: any) {
      const msg =
        err?.response?.data?.detail ||
        err?.message ||
        'Unable to delete this video entry. Please try again.'
      setPendingDeleteJob(null)
      setDeleteFeedback({ type: 'error', text: msg })
    } finally {
      setDeletingJob(false)
    }
  }

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Dark Navy Sidebar Navigation — Simplified 4-Page End-User Menu */}
      <aside
        className={`fixed inset-y-0 left-0 z-30 flex w-64 flex-col bg-navy-900 text-slate-200 transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-slate-800 px-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600 text-white">
              <Activity className="h-4 w-4" aria-hidden="true" />
            </div>
            <div>
              <p className="text-sm font-bold leading-tight text-white">TrafficPulse</p>
              <p className="text-[10px] font-medium uppercase tracking-wider text-slate-400">Traffic Monitoring</p>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close navigation menu"
            onClick={() => setMobileMenuOpen(false)}
            className="rounded p-1 text-slate-400 hover:text-white lg:hidden"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        <nav aria-label="Primary" className="mt-4 flex-1 px-2">
          <ul className="space-y-1">
            {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
              const active = page === id
              return (
                <li key={id}>
                  <button
                    type="button"
                    aria-current={active ? 'page' : undefined}
                    onClick={() => navigate(id)}
                    className="nav-item flex w-full items-center gap-3 rounded-lg px-3.5 py-2.5 text-left text-sm text-slate-300 transition-colors hover:bg-slate-800 hover:text-white"
                  >
                    <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{label}</span>
                  </button>
                </li>
              )
            })}
          </ul>
        </nav>

        <div className="border-t border-slate-800 bg-navy-950/80 px-5 py-4 text-[11px] text-slate-400">
          <p className="font-semibold text-slate-300">Roadside Traffic Analytics</p>
          <p className="mt-0.5 text-slate-500">Volume, Congestion & Forecasting</p>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-slate-200 bg-white/95 px-4 backdrop-blur lg:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-lg border border-slate-200 p-2 text-slate-700 lg:hidden"
            >
              <Menu className="h-4 w-4" aria-hidden="true" />
            </button>
            <p className="hidden text-xs font-semibold uppercase tracking-wider text-slate-500 sm:block">
              Roadside Traffic Monitoring & Congestion Forecasting
            </p>
          </div>

          <div className="flex items-center gap-3">
            <ActiveVideoSelector
              jobs={jobs}
              selectedJobId={selectedJobId}
              onSelectJob={setSelectedJobId}
              onRequestDelete={(job) => {
                setDeleteFeedback(null)
                setPendingDeleteJob(job)
              }}
            />
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 lg:p-6">
          {serviceError && (
            <div role="alert" className="mb-5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
              Unable to reach the traffic processing service right now. Please make sure the application is running and refresh.
            </div>
          )}

          {deleteFeedback && (
            <div
              role={deleteFeedback.type === 'error' ? 'alert' : 'status'}
              className={`mb-5 flex items-center justify-between gap-3 rounded-xl border px-4 py-3 text-xs font-medium ${
                deleteFeedback.type === 'success'
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                  : 'border-rose-200 bg-rose-50 text-rose-800'
              }`}
            >
              <div className="flex items-center gap-2">
                {deleteFeedback.type === 'success' ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
                ) : (
                  <AlertCircle className="h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
                )}
                <span>{deleteFeedback.text}</span>
              </div>
              <button
                type="button"
                aria-label="Dismiss notification"
                onClick={() => setDeleteFeedback(null)}
                className="rounded p-1 opacity-70 hover:opacity-100"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          )}

          {page === 'dashboard' && (
            <DashboardPage
              jobs={jobs}
              selectedJobId={selectedJobId}
              selectedDetail={selectedDetail}
              refreshing={refreshingDashboard}
              onSelectJob={setSelectedJobId}
              onNavigate={(p) => navigate(p as PageId)}
              onRefresh={refreshJobs}
              onRetryJob={handleRetryJob}
              onRequestDelete={(job) => {
                setDeleteFeedback(null)
                setPendingDeleteJob(job)
              }}
            />
          )}
          {page === 'video' && (
            <VideoAnalysisPage
              selectedDetail={selectedDetail}
              refreshingJob={refreshingJob}
              historyVersion={historyVersion}
              onJobCreated={handleJobCreated}
              onRefreshJob={refreshActiveJob}
            />
          )}
          {page === 'analytics' && <AnalyticsPage selectedDetail={selectedDetail} />}
          {page === 'forecasting' && <ForecastingPage selectedDetail={selectedDetail} />}
        </main>
      </div>

      <DeleteConfirmDialog
        job={pendingDeleteJob}
        deleting={deletingJob}
        onCancel={() => {
          if (!deletingJob) setPendingDeleteJob(null)
        }}
        onConfirm={handleConfirmDeleteJob}
      />
    </div>
  )
}
