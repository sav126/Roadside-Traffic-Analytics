import React, { useEffect, useId, useRef, useState } from 'react'
import { ChevronDown, Trash2 } from 'lucide-react'
import { JobState } from '../api/client'

interface Props {
  jobs: JobState[]
  selectedJobId: string | null
  onSelectJob: (jobId: string) => void
  onRequestDelete: (job: JobState) => void
}

export default function ActiveVideoSelector({
  jobs,
  selectedJobId,
  onSelectJob,
  onRequestDelete,
}: Props) {
  const [open, setOpen] = useState(false)
  const containerRef = useRef<HTMLDivElement | null>(null)
  const listId = useId()

  const selected = jobs.find((j) => j.job_id === selectedJobId) || jobs[0] || null

  useEffect(() => {
    if (!open) return
    const handlePointerDown = (e: PointerEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false)
      }
    }
    document.addEventListener('pointerdown', handlePointerDown)
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown)
      document.removeEventListener('keydown', handleKeyDown)
    }
  }, [open])

  if (jobs.length === 0) return null

  return (
    <div ref={containerRef} className="relative flex items-center gap-2 text-xs">
      <span className="hidden font-semibold text-slate-500 md:inline">Active Video:</span>
      <button
        type="button"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listId}
        onClick={() => setOpen((prev) => !prev)}
        className="inline-flex max-w-[260px] items-center justify-between gap-2 rounded-lg border border-slate-300 bg-slate-50 px-2.5 py-1.5 text-left text-xs font-medium text-slate-800 hover:bg-slate-100"
      >
        <span className="truncate">
          {selected ? `${selected.video_filename} (${selected.status})` : 'Select video'}
        </span>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 text-slate-500 transition-transform ${open ? 'rotate-180' : ''}`}
          aria-hidden="true"
        />
      </button>

      {open && (
        <ul
          id={listId}
          role="listbox"
          aria-label="Active Video History"
          className="absolute right-0 top-full z-40 mt-1.5 max-h-72 w-80 max-w-[calc(100vw-2rem)] overflow-y-auto rounded-xl border border-slate-200 bg-white p-1 shadow-lg"
        >
          {jobs.map((j) => {
            const isSelected = j.job_id === selectedJobId
            return (
              <li
                key={j.job_id}
                role="option"
                aria-selected={isSelected}
                className={`group flex items-center justify-between gap-2 rounded-lg px-2 py-1.5 transition-colors ${
                  isSelected ? 'bg-blue-50 text-blue-900' : 'text-slate-700 hover:bg-slate-100'
                }`}
              >
                <button
                  type="button"
                  onClick={() => {
                    onSelectJob(j.job_id)
                    setOpen(false)
                  }}
                  title={`${j.video_filename} (${j.status})`}
                  className="min-w-0 flex-1 truncate text-left text-xs font-medium"
                >
                  <span className="truncate">{j.video_filename}</span>{' '}
                  <span className={isSelected ? 'text-blue-700' : 'text-slate-500'}>({j.status})</span>
                </button>
                <button
                  type="button"
                  aria-label={`Delete ${j.video_filename} (${j.status})`}
                  title={
                    j.status === 'running' || j.status === 'queued'
                      ? 'Wait for processing to finish before deleting'
                      : `Delete ${j.video_filename}`
                  }
                  onClick={(e) => {
                    e.stopPropagation()
                    setOpen(false)
                    onRequestDelete(j)
                  }}
                  className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-md text-slate-400 transition-colors hover:bg-rose-50 hover:text-rose-600 focus-visible:bg-rose-50 focus-visible:text-rose-600"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
