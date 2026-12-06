import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const api = process.env.NOSE3D_API ?? 'http://127.0.0.1:8765'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { '@': path.resolve(import.meta.dirname, './src') } },
  build: { chunkSizeWarningLimit: 1500 },
  server: { host: '127.0.0.1', port: 5287, proxy: { '/api': api } },
  preview: { host: '127.0.0.1', port: 5287, proxy: { '/api': api } },
})
