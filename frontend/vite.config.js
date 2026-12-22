import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// proxy /api to the FastAPI backend so the frontend has no hardcoded host
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
