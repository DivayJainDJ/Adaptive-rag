import { defineConfig } from '@playwright/test'
export default defineConfig({
  testDir: './tests',
  testMatch: 'core.spec.ts',
  timeout: 240_000,
  expect: { timeout: 25_000 },
  workers: 1,
  use: {
    baseURL: process.env.KNOWLEDGEOPS_BROWSER_URL ?? 'http://127.0.0.1:5173',
    channel: process.env.KNOWLEDGEOPS_BROWSER_CHANNEL ?? 'chrome',
    viewport: { width: 1440, height: 950 },
    trace: 'retain-on-failure',
  },
})
