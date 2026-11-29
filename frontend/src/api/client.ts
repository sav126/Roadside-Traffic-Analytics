import axios from 'axios'

export const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000'

export const api = axios.create({
  baseURL: API_BASE,
  timeout: 60000,
})

export interface VideoRecord {
  video_id: string
  filename: string
  size_bytes: number
  width: number
  height: number
  fps: number
  total_frames: number
  duration_sec: number
  codec: string
  uploaded_at: string
}

export interface JobState {
  job_id: string
  video_id: string
  video_filename: string
  status: 'queued' | 'running' | 'completed' | 'failed' | 'interrupted'
  progress_pct: number
  frames_processed: number
  total_frames: number
  created_at: string
  started_at?: string | null
  completed_at?: string | null
  error?: string | null
  config: Record<string, any>
  summary?: {
    total_crossings: number
    unique_tracked_vehicles: number
    class_counts: Record<string, number>
    direction_counts?: Record<string, number>
    line_orientation?: string
    overall_volume_per_min: number
    mean_active_vehicles: number
    current_congestion: string | null
    predicted_congestion: string | null
    forecast_status: string | null
  } | null
  result_available: boolean
}

export interface JobDetailResponse {
  job: JobState
  result: {
    job_id: string
    video_id: string
    video_filename: string
    completed_at: string
    analysis: any
    forecast: any
  } | null
}

export const listVideos = async (): Promise<{ videos: VideoRecord[] }> => (await api.get('/api/videos')).data
export const uploadVideoFile = async (file: File, onProgress?: (pct: number) => void): Promise<VideoRecord> => {
  const form = new FormData()
  form.append('file', file)
  const res = await api.post('/api/videos/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (evt) => {
      if (evt.total && onProgress) {
        onProgress(Math.round((evt.loaded * 100) / evt.total))
      }
    },
  })
  return res.data
}

export interface DeleteJobResponse {
  deleted: boolean
  job_id: string
  video_id: string
  video_filename: string
  removed_artifacts: {
    job_directory_removed: boolean
    annotated_video_removed: boolean
    uploaded_video_removed: boolean
    uploaded_video_shared_retained: boolean
  }
  message: string
}

export const listJobs = async (): Promise<{ jobs: JobState[] }> => (await api.get('/api/jobs')).data
export const createJob = async (payload: Record<string, any>): Promise<JobState> => (await api.post('/api/jobs', payload)).data
export const getJobDetail = async (jobId: string): Promise<JobDetailResponse> => (await api.get(`/api/jobs/${jobId}`)).data
export const retryJob = async (jobId: string): Promise<JobState> => (await api.post(`/api/jobs/${jobId}/retry`)).data
export const deleteJob = async (jobId: string): Promise<DeleteJobResponse> => (await api.delete(`/api/jobs/${encodeURIComponent(jobId)}`)).data

export const listPemsDatasets = async () => (await api.get('/api/pems/datasets')).data
export const getPemsForecast = async (dataset: string, sensorId = 0, startIdx = 0, numSteps = 144) =>
  (await api.get(`/api/pems/forecast/${dataset}?sensor_id=${sensorId}&start_idx=${startIdx}&num_steps=${numSteps}`)).data

export const annotatedVideoUrl = (jobId: string) => `${API_BASE}/api/jobs/${jobId}/annotated-video`
export const uploadedVideoUrl = (videoId: string) => `${API_BASE}/api/videos/stream/${videoId}`
export const artifactDownloadUrl = (jobId: string, artifact: 'intervals_csv' | 'events_csv' | 'result_json') =>
  `${API_BASE}/api/jobs/${jobId}/download/${artifact}`
