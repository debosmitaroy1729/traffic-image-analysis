import React, { useEffect, useRef, useState } from 'react'
import { streamStart, streamUpload, streamStatus, streamResults, streamCurrent, streamStop, evidenceUrl } from './api.js'

export default function Stream() {
  const [mode, setMode] = useState('upload')
  const [file, setFile] = useState(null)
  const [assumeRed, setAssumeRed] = useState(true)
  const [budget, setBudget] = useState(3)
  const [status, setStatus] = useState(null)
  const [results, setResults] = useState([])
  const [current, setCurrent] = useState(null)
  const [busy, setBusy] = useState(false)
  const timer = useRef(null)

  function poll() {
    clearInterval(timer.current)
    timer.current = setInterval(async () => {
      setStatus(await streamStatus())
      setCurrent(await streamCurrent())
      setResults(await streamResults(12))
    }, 900)
  }
  useEffect(() => () => clearInterval(timer.current), [])

  async function start() {
    setBusy(true)
    try {
      const params = { assume_red: assumeRed, max: 20, budget }
      if (mode === 'upload') { if (!file) return; await streamUpload(file, params) }
      else await streamStart({ source: 'data/samples/traffic.mp4', camera: 'traffic', ...params })
      poll()
    } finally { setBusy(false) }
  }

  const m = status || {}
  const running = m.running
  const target = m.target || 0
  const processed = m.processed ?? 0
  const started = !!status
  const pct = !started ? 0
    : (!running && processed > 0) ? 100
    : target ? Math.min(100, Math.round((processed / target) * 100)) : 0

  const metrics = [
    ['queue lag', m.queue_lag ?? 0],
    ['workers', m.workers ?? 0],
    ['processed', processed],
    ['violations', m.violations_total ?? 0, '#3b82f6'],
    ['agent calls', m.api_calls ?? 0],
    ['shed', m.shed ?? 0],
  ]

  return (
    <div className="panel">
      <div className="page-head">
        <h2>Live video stream</h2>
        <p className="muted">Track + dedup per vehicle. Geometry/sequence violations (red-light · stop-line · wrong-side · parking) are decided in the loop; vehicles go to the agent for appearance checks (helmet · triple · seat-belt) + plate + law, paced by the job queue. Reasoning + violations appear live below.</p>
      </div>

      <div className="top-split">
        <div className="card control-panel">
          <div className="cp-row">
            <div className="seg">
              <button className={mode === 'upload' ? 'on' : ''} onClick={() => setMode('upload')}>Upload video</button>
              <button className={mode === 'sample' ? 'on' : ''} onClick={() => setMode('sample')}>Use sample</button>
            </div>
          </div>
          <div className="cp-row">
            {mode === 'upload'
              ? <label className="filepick"><input type="file" accept="video/*" hidden onChange={e => setFile(e.target.files[0])} /><span>{file ? `🎬 ${file.name}` : '📁 Choose a video file…'}</span></label>
              : <span className="muted">sample: data/samples/traffic.mp4</span>}
          </div>
          <div className="cp-row">
            <label className="chk"><input type="checkbox" checked={assumeRed} onChange={e => setAssumeRed(e.target.checked)} /> assume red</label>
            <label className="chk">agent budget <input type="number" min="0" max="20" value={budget} style={{ width: 60 }} onChange={e => setBudget(+e.target.value)} /></label>
          </div>
          <div className="cp-row actions-row">
            <button className="btn-start" onClick={start} disabled={busy || running || (mode === 'upload' && !file)}>
              {busy ? 'Starting…' : running ? '● Processing…' : '▶  Start processing'}
            </button>
            <button className="btn-stop" onClick={streamStop} disabled={!running}>■ Stop</button>
          </div>
        </div>

        <div className="card metrics-panel">
          <div className="mp-head">
            <span className={'status-dot ' + (running ? 'on' : '')} />
            <b>{running ? 'Processing…' : started ? 'Finished' : 'Idle'}</b>
            <span className="spacer" />
            <span className="muted small">{processed}/{target || '—'} jobs</span>
          </div>
          <div className="progress"><div className="progress-fill" style={{ width: pct + '%' }} /></div>
          <div className="metrics">
            {metrics.map(([label, value, accent]) => (
              <div className="metric" key={label}>
                <div className="metric-num" style={accent ? { color: accent } : null}>{value}</div>
                <div className="metric-label">{label}</div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {current && current.image && (
        <>
          <div className="section-title">{current.done ? '✅ Last analyzed' : '🔎 Now processing'}</div>
          <div className="card now-proc">
            <img className="np-img" src={current.image} alt="offender" />
            <div className="np-side">
              <div className="vhead">
                <b>{current.type}</b>
                {[...new Set(current.violations || [])].map(t => (
                  <span key={t} className="vbadge">{t}</span>
                ))}
                {current.done && (current.violations || []).length === 0 &&
                  <span className="muted small">no violation</span>}
                {current.done && <span className={`route ${current.route}`}>{current.route}</span>}
              </div>
              <div className="muted small">plate {current.plate || '…'}</div>
              <div className="timeline" style={{ marginTop: 10 }}>
                {current.steps.map((s, i) => (
                  <div key={i} className={'tl-item' + (s.obs ? ' tl-obs' : s.final ? ' tl-final' : '')}>
                    {s.action ? <><span className="dotc">💭</span>{s.thought} <span className="chip">{s.action}</span></>
                      : s.obs ? <>▸ {s.obs}</>
                      : <>✓ {s.final}</>}
                  </div>
                ))}
                {!current.done && <div className="tl-item muted small">analyzing… <span className="spin">●</span></div>}
              </div>
            </div>
          </div>
        </>
      )}

      <div className="section-title">Analyzed offenders</div>
      {results.length === 0
        ? <div className="card empty-state"><span className="big">🎬</span>No offenders analyzed yet — start a stream to see live agent analysis here.</div>
        : <div className="grid">
            {results.map(r => (
              <div key={r.id} className="rcard">
                <img src={evidenceUrl(r.id)} alt={r.id} loading="lazy" />
                <div className="body">
                  <div className="vhead"><b>{r.type}</b><span className={`route ${r.route}`}>{r.route}</span></div>
                  <div className="muted small">plate {r.plate || 'NONE'}</div>
                  {r.steps.length > 0
                    ? <div className="mini-tl">
                        {r.steps.map((s, i) => (
                          <div key={i} className="mini-item">
                            {s.action ? <><span className="dotc">💭</span>{s.thought} <span className="chip">{s.action}</span></>
                                      : <span className="muted">▸ {s.obs}</span>}
                          </div>
                        ))}
                      </div>
                    : <div className="muted small">no agent analysis (budget 0)</div>}
                </div>
              </div>
            ))}
          </div>}
    </div>
  )
}
