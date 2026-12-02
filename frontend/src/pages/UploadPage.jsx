import { useEffect, useRef, useState } from 'react'
import {
  uploadImages,
  getPendingJobs,
  getErroredJobs,
  retryJob,
  deleteJob,
  getJobImageUrl,
} from '../lib/api'
import { formatDateTime } from '../lib/format'
import { StatusBadge } from '../components/JobTable'
import Pagination from '../components/Pagination'

const ERRORED_PAGE_SIZE = 20
// keep in sync with the formats _check_content accepts in api/routers/extraction.py
const ALLOWED_TYPES = ['image/png', 'image/jpeg']
// keep in sync with _MAX_UPLOAD_FILES in api/routers/extraction.py
const MAX_UPLOAD_FILES = 50
// keep in sync with _MAX_UPLOAD_BYTES in api/routers/extraction.py
const MAX_UPLOAD_BYTES = 20 * 1024 * 1024

const REJECT_REASON_LABELS = {
  unsupported_type: 'unsupported file type',
  empty: 'empty file',
  too_large: 'file too large',
  type_mismatch: 'not a real PNG/JPEG',
  unreadable_image: 'corrupt or unreadable image',
  duplicate_in_batch: 'duplicate of another file in this upload',
}

function summarizeRejections(rejected) {
  const counts = {}
  for (const r of rejected) {
    counts[r.reason] = (counts[r.reason] || 0) + 1
  }
  return Object.entries(counts)
    .map(([reason, n]) => `${n} ${REJECT_REASON_LABELS[reason] ?? reason}`)
    .join(', ')
}

function summarizeWrongTypes(skipped) {
  const counts = {}
  for (const f of skipped) {
    const ext = f.name.includes('.') ? f.name.split('.').pop().toUpperCase() : 'no extension'
    counts[ext] = (counts[ext] || 0) + 1
  }
  const breakdown = Object.entries(counts)
    .map(([ext, n]) => `${n} ${ext}`)
    .join(', ')
  const noun = skipped.length === 1 ? 'file' : 'files'
  return `Skipped ${skipped.length} ${noun}: only PNG and JPEG are supported (${breakdown}).`
}

function fileIdentity(file) {
  return `${file.name}:${file.size}:${file.lastModified}`
}

function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export default function UploadPage() {
  const [files, setFiles] = useState([])
  const [error, setError] = useState(null)
  const [rejections, setRejections] = useState([])
  const [pendingJobs, setPendingJobs] = useState(null)
  const [erroredJobs, setErroredJobs] = useState(null)
  const [busyJobId, setBusyJobId] = useState(null)
  const [bulkBusy, setBulkBusy] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [erroredPage, setErroredPage] = useState(1)
  const [loadError, setLoadError] = useState(null)
  const fileInputRef = useRef(null)
  const latestLoad = useRef(0)
  const loadsInFlight = useRef(0)

  async function loadJobs() {
    const load = ++latestLoad.current
    loadsInFlight.current += 1
    try {
      const [pending, errored] = await Promise.all([
        getPendingJobs(),
        getErroredJobs(),
      ])
      // a newer load has started: its answer is the fresher one
      if (load !== latestLoad.current) return
      setPendingJobs(pending)
      setErroredJobs(errored)
      setLoadError(null)
    } catch (err) {
      if (load === latestLoad.current) setLoadError(err.message)
    } finally {
      loadsInFlight.current -= 1
    }
  }

  useEffect(() => {
    loadJobs()
    const interval = setInterval(() => {
      // don't stack polls on a slow server
      if (loadsInFlight.current === 0) loadJobs()
    }, 2000)
    return () => clearInterval(interval)
  }, [])

  async function runOnJob(action, jobId) {
    setBusyJobId(jobId)
    setError(null)
    try {
      await action(jobId)
    } catch (err) {
      setError(err.message)
    }
    // also after a failure: the server may have changed the job before failing
    await loadJobs()
    setBusyJobId(null)
  }

  function handleDelete(jobId) {
    if (!window.confirm(`Delete job ${jobId}? This cannot be undone.`)) return
    runOnJob(deleteJob, jobId)
  }

  // one at a time: a burst of requests would exhaust the API's database pool
  async function runOnAllErrored(action, verb) {
    const jobs = erroredJobs
    setBulkBusy(true)
    setError(null)
    let failed = 0
    for (const [i, item] of jobs.entries()) {
      try {
        await action(item.job_id)
      } catch (err) {
        // already retried or deleted elsewhere
        if (err.status === 404 || err.status === 409) continue
        failed += 1
        setError(`Could not ${verb} ${failed} of ${jobs.length} jobs. ${err.message}`)
        if (!err.status || err.status === 503) {
          setError(`Stopped after ${i} of ${jobs.length} jobs. ${err.message}`)
          break
        }
      }
    }
    await loadJobs()
    setBulkBusy(false)
  }

  function handleDeleteAll() {
    if (
      !window.confirm(
        `Delete all ${erroredJobs.length} errored jobs? This cannot be undone.`
      )
    )
      return
    runOnAllErrored(deleteJob, 'delete')
  }

  function addFiles(fileList) {
    const picked = Array.from(fileList)
    const wrongType = picked.filter((f) => !ALLOWED_TYPES.includes(f.type))
    const images = picked.filter((f) => ALLOWED_TYPES.includes(f.type))
    const wrongSize = images.filter((f) => f.size === 0 || f.size > MAX_UPLOAD_BYTES)
    const allowed = images.filter((f) => !wrongSize.includes(f))
    const notes = []
    if (wrongType.length > 0) notes.push(summarizeWrongTypes(wrongType))
    if (wrongSize.length > 0) {
      const names = wrongSize.map((f) => f.name).join(', ')
      notes.push(
        `Skipped files that are empty or over ${formatSize(MAX_UPLOAD_BYTES)}: ${names}.`
      )
    }
    setError(notes.length > 0 ? notes.join('\n') : null)
    setFiles((prev) => {
      const seen = new Set(prev.map(fileIdentity))
      const additions = allowed.filter((f) => !seen.has(fileIdentity(f)))
      return [...prev, ...additions]
    })
    // reset so picking the same file again (after removing it) still fires onChange
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  function removeFile(index) {
    setFiles((prev) => prev.filter((_, i) => i !== index))
  }

  async function handleSubmit(event) {
    event.preventDefault()
    if (files.length === 0 || tooManyFiles || uploading) return
    setUploading(true)
    setError(null)
    setRejections([])
    try {
      const result = await uploadImages(files)
      setRejections(result.rejected ?? [])
      setFiles([])
    } catch (err) {
      // without a status the jobs may exist: a blind retry would duplicate them
      setError(
        err.status
          ? err.message
          : `${err.message} The upload may still have gone through: check the pending jobs before trying again.`
      )
    } finally {
      setUploading(false)
    }
    loadJobs()
  }

  const totalSize = files.reduce((sum, f) => sum + f.size, 0)
  const tooManyFiles = files.length > MAX_UPLOAD_FILES

  const erroredTotalPages = erroredJobs
    ? Math.max(1, Math.ceil(erroredJobs.length / ERRORED_PAGE_SIZE))
    : 1
  const erroredCurrentPage = Math.min(erroredPage, erroredTotalPages)
  const erroredPageItems = erroredJobs
    ? erroredJobs.slice(
        (erroredCurrentPage - 1) * ERRORED_PAGE_SIZE,
        erroredCurrentPage * ERRORED_PAGE_SIZE
      )
    : null

  return (
    <div className="mx-auto w-full px-[5%] py-10">
      <h1 className="mb-6 text-2xl font-semibold">Upload — OCR Extraction</h1>

      <form onSubmit={handleSubmit}>
        <input
          ref={fileInputRef}
          type="file"
          accept={ALLOWED_TYPES.join(',')}
          multiple
          onChange={(e) => addFiles(e.target.files)}
          className="hidden"
        />

        <div className="flex items-center gap-3">
          <button
            type="button"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
            className="flex cursor-pointer items-center gap-2 rounded border border-edge-strong bg-surface-hover px-4 py-2 text-sm font-medium text-body hover:bg-elevated disabled:cursor-not-allowed disabled:opacity-40"
          >
            <svg
              className="h-4 w-4"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
            >
              <path
                d="M10 13V3m0 0L6 7m4-4l4 4M4 14v1.5A1.5 1.5 0 0 0 5.5 17h9a1.5 1.5 0 0 0 1.5-1.5V14"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            Add files
          </button>
          <button
            type="submit"
            disabled={files.length === 0 || tooManyFiles || uploading}
            className="cursor-pointer rounded bg-accent px-4 py-2 text-sm font-medium text-white hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-40"
          >
            {uploading
              ? 'Uploading…'
              : `Submit${files.length > 0 ? ` ${files.length}` : ''} for processing`}
          </button>
        </div>

        {files.length > 0 && (
          <div className="mt-4 max-w-2xl rounded border border-edge">
            <div className="flex items-center justify-between border-b border-edge px-3 py-2">
              <span className="text-sm text-muted">
                {files.length} file{files.length !== 1 ? 's' : ''} · {formatSize(totalSize)}
              </span>
              <button
                type="button"
                disabled={uploading}
                onClick={() => setFiles([])}
                className="cursor-pointer text-xs font-medium text-red-400 hover:underline disabled:cursor-not-allowed disabled:opacity-40"
              >
                Clear all
              </button>
            </div>
            {tooManyFiles && (
              <p role="alert" className="border-b border-edge px-3 py-2 text-sm text-red-400">
                Too many files: the maximum is {MAX_UPLOAD_FILES} per upload. Remove{' '}
                {files.length - MAX_UPLOAD_FILES} to continue.
              </p>
            )}
            <div className="flex max-h-64 flex-wrap gap-2 overflow-y-auto p-3">
              {files.map((file, i) => (
                <span
                  key={`${file.name}:${file.size}:${i}`}
                  className="inline-flex max-w-[14rem] items-center gap-1.5 rounded-full border border-edge bg-surface-hover py-1 pr-1.5 pl-3 text-xs"
                >
                  <span className="truncate text-body">{file.name}</span>
                  <button
                    type="button"
                    disabled={uploading}
                    onClick={() => removeFile(i)}
                    aria-label={`Remove ${file.name}`}
                    className="shrink-0 cursor-pointer rounded-full p-0.5 text-muted hover:bg-elevated hover:text-red-400 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <svg
                      className="h-3.5 w-3.5"
                      viewBox="0 0 20 20"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                    >
                      <path d="M6 6l8 8M14 6l-8 8" strokeLinecap="round" />
                    </svg>
                  </button>
                </span>
              ))}
            </div>
          </div>
        )}
      </form>

      {error && (
        <p role="alert" className="mt-4 text-sm whitespace-pre-line text-red-400">
          {error}
        </p>
      )}
      {loadError && (
        <p role="status" className="mt-4 text-sm text-amber-400">
          The job lists may be out of date. {loadError}
        </p>
      )}

      {rejections.length > 0 && (
        <div className="mt-4 max-w-2xl rounded border border-amber-500/40 px-3 py-2 text-sm">
          <div className="flex items-start justify-between gap-3">
            <p className="text-amber-400">
              Skipped {rejections.length} file{rejections.length !== 1 ? 's' : ''}:{' '}
              {summarizeRejections(rejections)}. The rest were accepted.
            </p>
            <button
              type="button"
              onClick={() => setRejections([])}
              className="shrink-0 cursor-pointer text-xs font-medium text-muted hover:underline"
            >
              Dismiss
            </button>
          </div>
          <details className="mt-1">
            <summary className="cursor-pointer text-xs text-muted">Show files</summary>
            <ul className="mt-2 max-h-48 space-y-1 overflow-y-auto">
              {rejections.map((r, i) => (
                <li key={`${r.filename}:${i}`} className="text-xs">
                  <span className="text-body">{r.filename}</span>
                  <span className="text-muted">
                    {' '}
                    — {REJECT_REASON_LABELS[r.reason] ?? r.reason}
                  </span>
                </li>
              ))}
            </ul>
          </details>
        </div>
      )}

      <h2 className="mt-10 mb-3 text-lg font-semibold">
        Pending jobs{pendingJobs && ` — ${pendingJobs.length}`}
      </h2>
      {pendingJobs && pendingJobs.length === 0 && (
        <p className="text-sm text-muted">Nothing currently processing.</p>
      )}
      {pendingJobs && pendingJobs.length > 0 && (
        <ul className="divide-y divide-edge rounded border border-edge">
          {pendingJobs.map((item) => (
            <li
              key={item.job_id}
              className="flex items-center justify-between px-4 py-2 text-sm"
            >
              <span className="font-medium">Job {item.job_id}</span>
              <span className="text-muted">{formatDateTime(item.created_at)}</span>
              <StatusBadge status={item.status} attempts={item.attempts} />
            </li>
          ))}
        </ul>
      )}

      <div className="mt-10 mb-3 flex items-center justify-between">
        <h2 className="text-lg font-semibold">
          Errored jobs{erroredJobs && ` — ${erroredJobs.length}`}
        </h2>
        {erroredJobs && erroredJobs.length > 0 && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busyJobId !== null || bulkBusy}
              onClick={() => runOnAllErrored(retryJob, 'retry')}
              className="cursor-pointer rounded border border-accent px-2 py-1 text-xs font-medium text-accent hover:bg-accent/10 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {bulkBusy ? 'Working…' : 'Retry all'}
            </button>
            <button
              type="button"
              disabled={busyJobId !== null || bulkBusy}
              onClick={handleDeleteAll}
              className="cursor-pointer rounded bg-red-600 px-2 py-1 text-xs font-medium text-white hover:bg-red-500 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {bulkBusy ? 'Working…' : 'Delete all'}
            </button>
          </div>
        )}
      </div>
      {erroredJobs && erroredJobs.length === 0 && (
        <p className="text-sm text-muted">Nothing has failed.</p>
      )}
      {erroredJobs && erroredJobs.length > 0 && (
        <>
          <ul className="divide-y divide-edge rounded border border-edge">
            {erroredPageItems.map((item) => (
              <li key={item.job_id} className="flex items-center gap-3 px-4 py-2 text-sm">
                <a
                  href={getJobImageUrl(item.job_id)}
                  target="_blank"
                  rel="noreferrer"
                  className="shrink-0"
                >
                  <img
                    src={getJobImageUrl(item.job_id)}
                    alt={`Document for job ${item.job_id}`}
                    loading="lazy"
                    className="h-10 w-10 rounded border border-edge object-cover"
                  />
                </a>
                <span className="font-medium">Job {item.job_id}</span>
                <span className="text-muted">{formatDateTime(item.created_at)}</span>
                <StatusBadge status={item.status} />
                <span className="flex-1 truncate text-xs text-muted" title={item.error}>
                  {item.error}
                </span>
                <button
                  type="button"
                  disabled={busyJobId !== null || bulkBusy}
                  onClick={() => runOnJob(retryJob, item.job_id)}
                  className="cursor-pointer rounded border border-accent px-2 py-1 text-xs font-medium text-accent hover:bg-accent/10 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Retry
                </button>
                <button
                  type="button"
                  disabled={busyJobId !== null || bulkBusy}
                  onClick={() => handleDelete(item.job_id)}
                  className="cursor-pointer rounded bg-red-600 px-2 py-1 text-xs font-medium text-white hover:bg-red-500 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Delete
                </button>
              </li>
            ))}
          </ul>
          <Pagination
            page={erroredCurrentPage}
            totalPages={erroredTotalPages}
            onPageChange={setErroredPage}
          />
        </>
      )}
    </div>
  )
}
