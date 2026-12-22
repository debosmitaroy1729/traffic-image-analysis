import React, { useState } from 'react'
import { analyzeStream } from './api.js'

const FEATURES = [
  { fi: '🪖', ft: 'Helmet check', fd: 'rider compliance' },
  { fi: '👥', ft: 'Triple riding', fd: 'head counting' },
  { fi: '🔢', ft: 'License plate', fd: 'detect + read' },
  { fi: '⚖️', ft: 'Law citation', fd: 'RAG over rules' },
]

export default function Analyze() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [log, setLog] = useState([])
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)

  function onFile(f) {
    setFile(f); setPreview(f ? URL.createObjectURL(f) : null)
    setLog([]); setResult(null)
  }

  async function run() {
    if (!file) return
    setBusy(true); setLog([]); setResult(null)
    try {
      await analyzeStream(file, ev => {
        if (ev.type === 'result') setResult(ev)
        else setLog(l => [...l, ev])
      })
    } finally { setBusy(false) }
  }

  const started = busy || log.length > 0 || result

  // ---- landing (idle) ----
  if (!started) {
    return (
      <div className="panel analyze-center">
        <div className="hero">
          <h2>Agentic traffic-violation analysis</h2>
          <p>Upload a traffic image. An autonomous agent perceives the scene,
             checks each violation type, reads plates, cites the law, and builds
             evidence — and you watch every step as it reasons.</p>
        </div>
        <Uploader {...{ preview, onFile, run, busy, file }} />
        <div className="feature-row">
          {FEATURES.map(f => (
            <div className="feature" key={f.ft}>
              <div className="fi">{f.fi}</div><div className="ft">{f.ft}</div><div className="fd">{f.fd}</div>
            </div>
          ))}
        </div>
      </div>
    )
  }

  // ---- run view ----
  return (
    <div className="panel">
      <div className="runbar card">
        <div className="muted small">{file?.name}</div>
        <button className="primary" onClick={run} disabled={busy}>{busy ? 'Analyzing…' : 'Re-analyze'}</button>
        <label className="link"><input type="file" accept="image/*" hidden onChange={e => onFile(e.target.files[0])} />change image</label>
      </div>

      <div className="analyze-run">
        <div className="run-left">
          <div className="card result-img">
            <img src={result?.annotated || preview} alt="result" />
          </div>
          {result && <Summary result={result} />}
        </div>

        <div className="run-right card">
          <div className="section-title">🤖 Agent reasoning {busy && <span className="spin">●</span>}</div>
          <div className="timeline">
            {log.map((e, i) => <TLItem key={i} e={e} />)}
            {busy && <div className="tl-item muted small">thinking…</div>}
          </div>
        </div>
      </div>
    </div>
  )
}

function Uploader({ preview, onFile, run, busy, file }) {
  return (
    <div className="uploader card">
      <label className="dropzone">
        <input type="file" accept="image/*" hidden onChange={e => onFile(e.target.files[0])} />
        {preview ? <img src={preview} alt="preview" />
          : <div className="dz-empty"><span className="dz-icon">🖼️</span>Drop an image or click to browse<div className="small">JPG · PNG</div></div>}
      </label>
      <button className="primary" onClick={run} disabled={!file || busy}>{busy ? 'Analyzing…' : 'Run agent'}</button>
    </div>
  )
}

function TLItem({ e }) {
  if (e.type === 'step')
    return <div className="tl-item"><div className="tl-thought">💭 {e.thought}</div><span className="chip">{e.action}</span></div>
  if (e.type === 'observation')
    return <div className="tl-item tl-obs">▸ <b>{e.action}</b>: {e.observation}</div>
  if (e.type === 'finalize')
    return <div className="tl-item tl-final">✓ {e.result}</div>
  if (e.type === 'error')
    return <div className="tl-item tl-err">⚠ {e.message}</div>
  return null
}

function Summary({ result }) {
  return (
    <div className="card result-meta">
      <div className="section-title">Scene</div>
      <p>{result.scene} · {Object.entries(result.counts || {}).map(([k, v]) => `${v} ${k}`).join(' · ') || 'no detections'}</p>

      <div className="section-title">Violations ({result.violations.length})</div>
      {result.violations.length === 0 && <p className="muted small">none</p>}
      {result.violations.map((v, i) => (
        <div key={i} className="vcard">
          <div className="vhead"><b>{v.type}</b><span className="conf">{(v.confidence * 100).toFixed(0)}%</span></div>
          <div className="muted small">{v.note}</div>
        </div>
      ))}

      <div className="section-title">Plates</div>
      {result.plates.length === 0 && <p className="muted small">none</p>}
      {result.plates.map((p, i) => (
        <div key={i} className="vcard"><div className="vhead"><b>{p.text || 'unreadable'}</b><span className="conf">{(p.conf * 100).toFixed(0)}%</span></div></div>
      ))}

      {result.laws?.length > 0 && <>
        <div className="section-title">⚖️ Applicable law</div>
        {result.laws.map((l, i) => <div key={i} className="vcard small">{l}</div>)}
      </>}
    </div>
  )
}
