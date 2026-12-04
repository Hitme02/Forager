import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// demo/server.py serves the API on 8780; in development Vite proxies to it.
export default defineConfig({
  plugins: [react()],
  server: { port: 5174, proxy: { '/api': 'http://127.0.0.1:8780' } },
  build: { outDir: 'dist', chunkSizeWarningLimit: 1200 },
})
