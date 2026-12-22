export async function analyze(file) {
  const fd = new FormData()
  fd.append('file', file)
  const r = await fetch('/api/analyze', { method: 'POST', body: fd })
  return r.json()
}

// streams NDJSON agent events; calls onEvent(obj) for each line
export async function analyzeStream(file, onEvent) {
  const fd = new FormData()
  fd.append('file', file)
  const res = await fetch('/api/analyze/stream', { method: 'POST', body: fd })
  const reader = res.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    const lines = buf.split('\n')
    buf = lines.pop()
    for (const line of lines) {
      if (line.trim()) onEvent(JSON.parse(line))
    }
  }
}

export async function getViolations(params = {}) {
  const q = new URLSearchParams(
    Object.entries(params).filter(([, v]) => v)).toString()
  const r = await fetch('/api/violations' + (q ? `?${q}` : ''))
  return r.json()
}

export async function getSummary() {
  const r = await fetch('/api/violations/summary')
  return r.json()
}

export async function review(id, action) {
  const r = await fetch(`/api/review/${id}?action=${action}`, { method: 'POST' })
  return r.json()
}

export const evidenceUrl = (id) => `/api/evidence/${id}/image`

export async function streamStart(params) {
  const q = new URLSearchParams(params).toString()
  const r = await fetch('/api/stream/start?' + q, { method: 'POST' })
  return r.json()
}

export async function streamUpload(file, params = {}) {
  const q = new URLSearchParams(params).toString()
  const fd = new FormData()
  fd.append('file', file)
  const r = await fetch('/api/stream/upload?' + q, { method: 'POST', body: fd })
  return r.json()
}

export async function streamStatus() {
  const r = await fetch('/api/stream/status')
  return r.json()
}

export async function streamResults(limit = 12) {
  const r = await fetch('/api/stream/results?limit=' + limit)
  return r.json()
}

export async function streamCurrent() {
  const r = await fetch('/api/stream/current')
  return r.json()
}

export async function streamStop() {
  const r = await fetch('/api/stream/stop', { method: 'POST' })
  return r.json()
}
