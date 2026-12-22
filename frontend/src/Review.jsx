import React, { useEffect, useState } from 'react'
import { getViolations, review, evidenceUrl } from './api.js'

const ROUTES = ['', 'AUTO_ISSUE', 'REVIEW', 'DISMISSED']
const TYPES = ['', 'HELMET', 'TRIPLE_RIDING', 'RED_LIGHT']

export default function Review() {
  const [filters, setFilters] = useState({ route: '', type: '', plate: '' })
  const [rows, setRows] = useState([])

  async function load() { setRows(await getViolations(filters)) }
  useEffect(() => { load() }, [])

  async function act(id, action) { await review(id, action); load() }

  return (
    <div className="panel">
      <div className="page-head">
        <h2>Review queue</h2>
        <p className="muted">Search recorded violations and confirm or dismiss each as evidence.</p>
      </div>
      <div className="row filters">
        <select value={filters.route} onChange={e => setFilters({ ...filters, route: e.target.value })}>
          {ROUTES.map(r => <option key={r} value={r}>{r || 'any route'}</option>)}
        </select>
        <select value={filters.type} onChange={e => setFilters({ ...filters, type: e.target.value })}>
          {TYPES.map(t => <option key={t} value={t}>{t || 'any type'}</option>)}
        </select>
        <input placeholder="plate contains…" value={filters.plate}
               onChange={e => setFilters({ ...filters, plate: e.target.value })} />
        <button className="primary" onClick={load}>Search</button>
        <span className="muted small">{rows.length} record(s)</span>
      </div>

      <div className="grid">
        {rows.length === 0 && <p className="muted">no records</p>}
        {rows.map(r => (
          <div key={r.id} className="rcard">
            <img src={evidenceUrl(r.id)} alt={r.id} loading="lazy" />
            <div className="body">
              <div className="vhead"><b>{r.violation_type}</b><span className={`route ${r.route}`}>{r.route}</span></div>
              <div className="muted small">{r.vehicle} · plate {r.plate || 'NONE'}</div>
              <div className="muted small">{r.camera_id} · {r.timestamp}</div>
              <div className="actions">
                <button className="confirm" onClick={() => act(r.id, 'confirm')}>Confirm</button>
                <button className="dismiss" onClick={() => act(r.id, 'dismiss')}>Dismiss</button>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
