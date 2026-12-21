import { resolve } from 'node:path'
import { expect, test, type Page } from '@playwright/test'

async function capture(page: Page, screen: string) {
  const original = page.viewportSize()!
  for (const [size, viewport] of Object.entries({
    desktop: { width: 1440, height: 950 }, mobile: { width: 390, height: 844 },
  })) {
    await page.setViewportSize(viewport)
    await page.evaluate(() => document.fonts.ready)
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(viewport.width)
    if (process.env.KO_RELEASE_SHOTS === '1') {
      await page.screenshot({ path: resolve('../docs/release', `${screen}-${size}.png`), animations: 'disabled', fullPage: true })
    }
  }
  await page.setViewportSize(original)
}

async function register(page: Page, name: string) {
  await page.goto('/chat')
  await expect(page.getByRole('heading', { name: 'Sign in', exact: true })).toBeVisible()
  if (name.startsWith('core-')) await capture(page, 'login')
  await page.getByRole('button', { name: 'Create an account', exact: true }).click()
  if (name.startsWith('core-')) await capture(page, 'registration')
  await page.getByLabel('Username').fill(name)
  await page.getByLabel('Password').fill('knowledgeops-core-test-93')
  await page.getByRole('button', { name: 'Create account', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Adaptive chat' })).toBeVisible()
}

test('private uploads, cited chat, persisted history, deletion and sign-out', async ({ page, browser, context }) => {
  const seed = Date.now().toString(36)
  await register(page, 'core-' + seed)
  expect((await context.cookies()).find(cookie => cookie.name === 'knowledgeops_session')?.httpOnly).toBe(true)
  await page.getByRole('link', { name: 'Documents', exact: true }).click()
  await page.getByRole('button', { name: 'Upload files' }).click()
  await page.getByLabel('Files', { exact: true }).setInputFiles([
    resolve('../demo/data/tickets.csv'),
    resolve('../demo/data/sla-policy.txt'),
  ])
  await page.getByRole('button', { name: 'Queue files' }).click()
  await expect(page.getByRole('row').filter({ hasText: 'tickets.csv' })).toContainText(/completed/i)
  await expect(page.getByRole('row').filter({ hasText: 'sla-policy.txt' })).toContainText(/completed/i)
  await page.getByRole('button', { name: 'tickets.csv', exact: true }).click()
  await expect(page.getByText('Payments', { exact: true }).first()).toBeVisible()

  await page.getByRole('button', { name: 'Dismiss upload results' }).click()
  await capture(page, 'documents')
  await page.getByRole('link', { name: 'Chat', exact: true }).click()
  const question = 'What is elapsed_minutes for T-101 in the table?'
  await page.getByLabel('Sources', { exact: true }).selectOption('documents')
  await page.getByLabel('Ask a question').fill(question)
  await page.getByRole('button', { name: 'Send question' }).click()
  await expect(page.locator('.answer > .sources summary').filter({ hasText: 'tickets.csv' }).first()).toBeVisible({ timeout: 65_000 })
  await expect(page.locator('.answer').first()).toContainText(/elapsed_minutes: 51/i)
  await page.locator('.answer > .sources summary').filter({ hasText: 'tickets.csv' }).first().click()
  await page.getByText('Route and evidence', { exact: true }).click()
  await expect(page.locator('.inspector')).toBeVisible()
  await capture(page, 'chat')
  await page.reload()
  await expect(page.getByText(question, { exact: true }).first()).toBeVisible()
  const privatePath = new URL(page.url()).pathname.replace('/chat/', '/api/conversations/')

  const other = await browser.newPage({ viewport: { width: 390, height: 844 } })
  try {
    await register(other, 'other-' + seed)
    expect((await other.request.get(privatePath)).status()).toBe(404)
    expect((await other.request.get('/api/knowledge/documents')).ok()).toBe(true)
    await other.getByRole('button', { name: 'Open navigation' }).click()
    await other.getByRole('link', { name: 'Documents', exact: true }).click()
    await expect(other.getByText('No documents in this view')).toBeVisible()
  } finally {
    await other.close()
  }

  await page.getByRole('link', { name: 'Documents', exact: true }).click()
  await page.getByRole('button', { name: 'tickets.csv', exact: true }).click()
  page.once('dialog', dialog => dialog.accept())
  await page.getByRole('button', { name: 'Delete document' }).click()
  await expect(page.getByRole('row').filter({ hasText: 'tickets.csv' })).toHaveCount(0)
  await page.getByRole('link', { name: 'Settings', exact: true }).click()
  await expect(page.getByText('qwen2.5:3b', { exact: true })).toBeVisible()
  await capture(page, 'settings')
  await page.getByLabel('Account menu').click()
  await page.getByRole('button', { name: 'Sign out' }).click()
  await expect(page.getByRole('button', { name: 'Create an account', exact: true })).toBeVisible()
  await page.getByLabel('Username').fill('core-' + seed)
  await page.getByLabel('Password').fill('knowledgeops-core-test-93')
  await page.getByRole('button', { name: 'Sign in', exact: true }).click()
  await expect(page.getByRole('navigation', { name: 'Workspace navigation' })).toBeVisible()
})
