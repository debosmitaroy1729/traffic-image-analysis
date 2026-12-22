import React, { useEffect, useState } from 'react'
import {
  PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, Tooltip,
  ResponsiveContainer, Legend, CartesianGrid,
} from 'recharts'
import { getSummary } from './api.js'

const PALETTE = ['#2d6cdf', '#e0556e', '#f0a83a', '#1e9e5a', '#9b59b6', '#16a3a3']
const ROUTE_COLOR = { AUTO_ISSUE: '#1e9e5a', REVIEW: '#f0a83a', DISMISSED: '#a33', DEFER: '#888' }

const toData = (obj) => Object.entries(obj || {}).map(([name, value]) => ({ name, value }))

export default function Dashboard() {
  const [s, setS] = useState(null)

  useEffect(() => {
    const load = () => getSummary().then(setS)
    load()
    const t = setInterval(load, 4000)   // live refresh
    return () => clearInterval(t)
  }, [])

  if (!s) return <div className="panel"><p className="muted">loading…</p></div>

  const routes = s.by_route || {}
  const kpis = [
    { label: 'Total violations', value: s.total, color: '#2d6cdf' },
    { label: 'Auto-issue', value: routes.AUTO_ISSUE || 0, color: ROUTE_COLOR.AUTO_ISSUE },
    { label: 'Review', value: routes.REVIEW || 0, color: ROUTE_COLOR.REVIEW },
    { label: 'Dismissed', value: routes.DISMISSED || 0, color: ROUTE_COLOR.DISMISSED },
  ]
  const byType = toData(s.by_violation)
  const byVehicle = toData(s.by_vehicle)
  const byRoute = toData(s.by_route)

  return (
    <div className="panel dashboard">
      <div className="page-head">
        <h2>Dashboard</h2>
        <p className="muted">Live violation analytics across uploads and video streams.</p>
      </div>
      <div className="kpi-row">
        {kpis.map(k => (
          <div className="kpi-card" key={k.label}>
            <div className="kpi-num" style={{ color: k.color }}>{k.value}</div>
            <div className="kpi-label">{k.label}</div>
          </div>
        ))}
      </div>

      <div className="charts">
        <Card title="Violations by type">
          <ResponsiveContainer width="100%" height={240}>
            <PieChart>
              <Pie data={byType} dataKey="value" nameKey="name" innerRadius={55}
                   outerRadius={90} paddingAngle={2}>
                {byType.map((e, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
              </Pie>
              <Tooltip {...TIP} />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </Card>

        <Card title="Routing decisions">
          <ResponsiveContainer width="100%" height={240}>
            <PieChart>
              <Pie data={byRoute} dataKey="value" nameKey="name" outerRadius={90} label>
                {byRoute.map((e, i) => <Cell key={i} fill={ROUTE_COLOR[e.name] || PALETTE[i % PALETTE.length]} />)}
              </Pie>
              <Tooltip {...TIP} />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </Card>

        <Card title="By vehicle type" wide>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={byVehicle}>
              <CartesianGrid strokeDasharray="3 3" stroke="#2a3040" />
              <XAxis dataKey="name" stroke="#8a92a6" />
              <YAxis allowDecimals={false} stroke="#8a92a6" />
              <Tooltip {...TIP} cursor={{ fill: '#ffffff10' }} />
              <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                {byVehicle.map((e, i) => <Cell key={i} fill={PALETTE[i % PALETTE.length]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>
      <p className="muted small">live — refreshes every 4s</p>
    </div>
  )
}

const TIP = {
  contentStyle: { background: '#1b1f2a', border: '1px solid #2a3040', borderRadius: 8, color: '#e6e8ee' },
}

function Card({ title, children, wide }) {
  return (
    <div className={'chart-card' + (wide ? ' wide' : '')}>
      <h3>{title}</h3>
      {children}
    </div>
  )
}
