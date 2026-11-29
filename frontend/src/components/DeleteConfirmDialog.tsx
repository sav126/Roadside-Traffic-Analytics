import React, { useEffect, useId, useRef } from 'react'
import { AlertTriangle, Loader2 } from 'lucide-react'
import { JobState } from '../api/client'

interface Props {
  job: JobState | null
  deleting: boolean
  onCancel: () => void
  onConfirm: (job: JobState) => void
}

export default function DeleteConfirmDialog({ job, deleting, onCancel, onConfirm }: Props) {
  const dialogRef = useRef<HTMLDialogElement | null>(null)
  const titleId = useId()
  const descId = useId()

  useEffect(() => {
    const dlg = dialogRef.current
    if (!dlg) return
    if (job) {
      if (!dlg.open) {
        dlg.returnValue = ''
        dlg.showModal()
      }
    } else if (dlg.open) {
      dlg.close()
      dlg.returnValue = ''
    }
  }, [job])

  const handleClose = () => {
    const dlg = dialogRef.current
    if (dlg) {
      dlg.returnValue = ''
    }
    if (!deleting && job) {
      onCancel()
    }
  }

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      aria-describedby={descId}
      onCancel={(e) => {
        if (deleting) {
          e.preventDefault()
          return
        }
        onCancel()
      }}
      onClose={handleClose}
      className="w-full max-w-md rounded-xl border border-slate-200 bg-white p-0 text-slate-900 shadow-xl"
    >
      {job && (
        <div className="p-5">
          <div className="flex items-start gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-rose-50 text-rose-600">
              <AlertTriangle className="h-4 w-4" aria-hidden="true" />
            </div>
            <div className="min-w-0 flex-1">
              <h1 id={titleId} className="text-sm font-bold text-slate-900">
                Confirm Deletion
              </h1>
              <p id={descId} className="mt-1.5 text-xs leading-relaxed text-slate-600">
                Delete this video and its associated results? This action cannot be undone.
              </p>
              <p
                className="mt-2.5 truncate rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700"
                title={`${job.video_filename} (${job.status})`}
              >
                {job.video_filename} <span className="text-slate-500">({job.status})</span>
              </p>
            </div>
          </div>

          <div className="mt-5 flex items-center justify-end gap-2">
            <button
              type="button"
              autoFocus
              disabled={deleting}
              onClick={onCancel}
              className="rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={deleting}
              onClick={() => onConfirm(job)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-60"
            >
              {deleting ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  Deleting...
                </>
              ) : (
                'Delete'
              )}
            </button>
          </div>
        </div>
      )}
    </dialog>
  )
}
