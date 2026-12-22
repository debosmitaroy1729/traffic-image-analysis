import React, { useState } from 'react'
import Analyze from './Analyze.jsx'
import Stream from './Stream.jsx'
import Dashboard from './Dashboard.jsx'

const TABS = { analyze: 'Analyze', stream: 'Stream', dashboard: 'Dashboard' }

export default function App() {
  const [tab, setTab] = useState('analyze')
  return (
    <>
      <header className="topbar">
        <div className="brand"><span className="logo">🚦</span><span>Traffic Violation Analyzer</span></div>
        <nav className="tabs">
          {Object.entries(TABS).map(([k, label]) => (
            <button key={k} className={tab === k ? 'active' : ''} onClick={() => setTab(k)}>{label}</button>
          ))}
        </nav>
      </header>
      <main className="content">
        {tab === 'analyze' && <Analyze />}
        {tab === 'stream' && <Stream />}
        {tab === 'dashboard' && <Dashboard />}
      </main>
    </>
  )
}
