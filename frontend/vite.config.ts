import { defineConfig } from 'vite'
import tailwind from '@tailwindcss/vite'

const proxy = { '/api': {
  target: process.env.KNOWLEDGEOPS_API_URL ?? 'http://127.0.0.1:8001',
  rewrite: (path: string) => path.replace(/^\/api(?=\/|$)/, ''),
} }
export default defineConfig({
  plugins: [tailwind()],
  server: { host: '127.0.0.1', port: 5173, strictPort: true, proxy },
  preview: { host: '127.0.0.1', port: 4173, strictPort: true, proxy },
})
