const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8001'

// FastAPI sends a string for our own errors and a list for validation errors
function describeDetail(detail) {
  if (typeof detail === 'string') return detail
  if (!Array.isArray(detail)) return null
  return detail
    .map(({ loc = [], msg }) => {
      const field = loc
        .filter((part) => part !== 'body')
        .map((part) => (typeof part === 'number' ? `#${part + 1}` : part.replaceAll('_', ' ')))
        .join(' ')
      return field ? `${field}: ${msg}` : msg
    })
    .join('\n')
}

async function request(path, options) {
  let response
  try {
    response = await fetch(`${API_BASE}${path}`, options)
  } catch {
    // no error.status: the request may or may not have been processed
    throw new Error('Could not get a response from the server.')
  }
  if (!response.ok) {
    const text = await response.text()
    let message = text
    try {
      message = describeDetail(JSON.parse(text).detail) ?? text
    } catch {
      // not JSON: keep the raw body
    }
    const error = new Error(`${response.status}: ${message}`)
    error.status = response.status
    throw error
  }
  return response.json()
}

export function uploadImages(files) {
  const formData = new FormData()
  for (const file of files) {
    formData.append('files', file)
  }
  return request('/extraction/upload_image', { method: 'POST', body: formData })
}

export function getJobStatus(jobId) {
  return request(`/extraction/status/${jobId}`)
}

export function getReviewQueue() {
  return request('/ledger/review')
}

export function getResolvedLedger() {
  return request('/ledger/resolved')
}

export function getPendingJobs() {
  return request('/ledger/pending')
}

export function getErroredJobs() {
  return request('/ledger/errored')
}

export function getJobDetail(jobId) {
  return request(`/ledger/${jobId}`)
}

export function submitJobEdit(jobId, invoice) {
  return request(`/ledger/${jobId}/edit`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(invoice),
  })
}

export function getJobImageUrl(jobId) {
  return `${API_BASE}/extraction/image/${jobId}`
}

export function deleteJob(jobId) {
  return request(`/ledger/${jobId}`, { method: 'DELETE' })
}

export function retryJob(jobId) {
  return request(`/ledger/${jobId}/retry`, { method: 'POST' })
}