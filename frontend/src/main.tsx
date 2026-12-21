import { Suspense, useEffect, useState, type FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { QueryClient, QueryClientProvider, useQueryClient } from '@tanstack/react-query'
import { BookOpen, Command, LogOut, MessageSquare, Moon, PanelLeft, Settings2, Sun } from 'lucide-react'
import { advanceSession, ApiError, request, useRead, useWrite } from './api'
import { Button } from './components/ui/button'
import { Input } from './components/ui/input'
import { Field, Loading, Notice, Workspace } from './shared'
import { Chat } from './chat'
import { Library } from './library'

import type { Basis } from './types'
import '@fontsource-variable/geist'
import './styles.css'


const privateQueries = { predicate: (query: { queryKey: readonly unknown[] }) => query.queryKey[0] !== '/auth/me' }
const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: 1500, refetchOnWindowFocus: false }, mutations: { retry: false } } })
const nav = [
  ['/chat', 'Chat', MessageSquare], ['/library', 'Documents', BookOpen], ['/settings', 'Settings', Settings2],
] as const

function Settings() {
  const settings = useRead<{ provider: string; model: string }>('/workspace/settings')
  return <section className="page"><h1>Settings</h1><Notice error={settings.error}/>
    {settings.isPending && <Loading/>}
    {settings.data && <div className="panel settings-panel"><dl>
      <dt>Inference provider</dt><dd>{settings.data.provider}</dd>
      <dt>Model</dt><dd>{settings.data.model}</dd>
    </dl><p className="muted">Theme is available in the top bar. Change chunking from a document’s index settings.</p></div>}
  </section>
}

function ThemeButton() {
  const [dark, setDark] = useState(() => localStorage.getItem('ko-theme') === 'dark')
  useEffect(() => { document.documentElement.dataset.theme = dark ? 'dark' : 'light'; localStorage.setItem('ko-theme', dark ? 'dark' : 'light') }, [dark])
  return <Button variant="ghost" size="icon" aria-label={dark ? 'Use light theme' : 'Use dark theme'} onClick={() => setDark(!dark)}>{dark ? <Sun size={18}/> : <Moon size={18}/>}</Button>
}
function Brand() { return <span className="brand"><span className="brand-icon"><Command size={19}/></span><strong>KnowledgeOps</strong></span> }

function SignIn() {
  const [register, setRegister] = useState(false)
  const [error, setError] = useState<unknown>(null)
  const form = useWrite<{ username: string }>()
  const cache = useQueryClient()
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setError(null)
    const body = Object.fromEntries(new FormData(event.currentTarget))
    try {
      if (register) await request('/auth/register', { method: 'POST', body })
      const user = await form.mutateAsync({ path: '/auth/browser-session', body })
      advanceSession()
      cache.removeQueries(privateQueries)
      cache.setQueryData(['/auth/me', undefined], user)
    } catch (cause) { setError(cause) }
  }
  return <main className="login"><div className="login-bar"><Brand/><ThemeButton/></div>
    <div className="login-body"><section className="login-copy"><BookOpen size={32} aria-hidden="true"/><h1>Your knowledge workspace</h1><p>Ask questions about your documents, search the web, and open the sources behind an answer.</p><ul><li>Private document library</li><li>Answers with source citations</li></ul></section>
      <form className="panel login-form" onSubmit={submit}><h2>{register ? 'Create an account' : 'Sign in'}</h2>
        <Field label="Username"><Input name="username" required autoComplete="username" minLength={3} maxLength={32}/></Field>
        <Field label="Password"><Input name="password" type="password" required autoComplete={register ? 'new-password' : 'current-password'} minLength={10} maxLength={128}/></Field>
        <Notice error={error}/><Button disabled={form.isPending}>{form.isPending ? 'Signing in…' : register ? 'Create account' : 'Sign in'}</Button>
        <Button type="button" variant="ghost" onClick={() => { setRegister(!register); setError(null) }}>{register ? 'Back to sign in' : 'Create an account'}</Button>
      </form>
    </div>
  </main>
}
function Shell({ username }: { username: string }) {
  const cache = useQueryClient()
  const bases = useRead<{ bases: Basis[] }>('/knowledge/bases')
  const [scope, setScope] = useState<string[] | null>(null)
  const [collapsed, setCollapsed] = useState(false)
  const [mobile, setMobile] = useState(false)
  const signout = useWrite()
  const location = useLocation()
  const section = nav.find(([path]) => location.pathname.startsWith(path))?.[1] ?? 'Adaptive chat'
  useEffect(() => {
    if (!mobile) return
    const close = (event: KeyboardEvent) => { if (event.key === 'Escape') setMobile(false) }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [mobile])
  const options = bases.data?.bases ?? []
  const selected = scope === null ? options.map(base => base.id) : scope.filter(key => options.some(base => base.id === key))
  return <Workspace.Provider value={{ bases: options, selected }}>
    <div className={`shell ${collapsed ? 'collapsed' : ''} ${mobile ? 'mobile-open' : ''}`}>
      {mobile && <button className="scrim" aria-label="Close navigation" onClick={() => setMobile(false)}/>}
      <aside className="sidebar" id="workspace-navigation"><div className="sidebar-top"><Brand/></div>
        <nav aria-label="Workspace navigation">{nav.map(([to, label, Icon]) => <NavLink key={to} to={to} title={label} onClick={() => setMobile(false)}><Icon size={19}/><span>{label}</span></NavLink>)}</nav>
      </aside>
      <div className="work"><header className="topbar">
        <Button className="desktop-toggle" size="icon" variant="ghost" aria-label={collapsed ? 'Expand navigation' : 'Collapse navigation'} onClick={() => setCollapsed(!collapsed)}><PanelLeft size={19}/></Button>
        <Button className="mobile-toggle" size="icon" variant="ghost" aria-label="Open navigation" aria-expanded={mobile} aria-controls="workspace-navigation" onClick={() => setMobile(!mobile)}><PanelLeft size={19}/></Button>
        <span className="workspace-title">{section}</span>
        <div className="top-actions">{options.length > 1 && <details className="scope"><summary>{bases.isPending ? 'Loading bases…' : selected.length === options.length ? 'All knowledge bases' : `${selected.length} selected`}</summary><div className="scope-menu">
          <strong>Search scope</strong>
          {options.map(base => <label className="check" key={base.id}><input type="checkbox" checked={selected.includes(base.id)}
            onChange={event => setScope(event.target.checked ? [...selected, base.id] : selected.filter(key => key !== base.id))}/>{base.name}</label>)}
          <Button type="button" variant="ghost" onClick={() => setScope(null)}>Select all</Button>
        </div></details>}<ThemeButton/><details className="scope account"><summary aria-label="Account menu"><span className="initial">{username.slice(0, 1).toUpperCase()}</span></summary><div className="scope-menu"><strong>{username}</strong><Button title="Sign out" aria-label="Sign out" size="icon" variant="ghost" disabled={signout.isPending}
            onClick={async () => { try { await cache.cancelQueries(privateQueries); await signout.mutateAsync({ path: '/auth/logout' }); advanceSession(); cache.removeQueries(privateQueries); cache.setQueryData(['/auth/me', undefined], null) } catch { /* shown below */ } }}><LogOut size={17}/></Button><Notice error={signout.error}/></div></details></div>
      </header><main className="main"><Notice error={bases.error}/><Suspense fallback={<Loading/>}><Routes>
        <Route path="/chat/:threadId?" element={<Chat/>}/><Route path="/library" element={<Library/>}/>
        <Route path="/settings" element={<Settings/>}/>
        <Route path="*" element={<Navigate to="/chat" replace/>}/>
      </Routes></Suspense></main></div>
    </div>
  </Workspace.Provider>
}
function App() {
  const cache = useQueryClient()
  const me = useRead<{ username: string } | null>('/auth/me')
  useEffect(() => {
    const expire = () => { void cache.cancelQueries(privateQueries); cache.removeQueries(privateQueries); cache.setQueryData(['/auth/me', undefined], null) }
    window.addEventListener('session-expired', expire)
    return () => window.removeEventListener('session-expired', expire)
  }, [cache])
  if (me.isPending) return <div className="startup"><Loading>Opening workspace…</Loading></div>
  if (me.error && !(me.error instanceof ApiError && me.error.status === 401)) {
    return <div className="startup"><Notice error={me.error}/><Button onClick={() => void me.refetch()}>Try again</Button></div>
  }
  return me.data ? <Shell key={me.data.username} username={me.data.username}/> : <SignIn/>
}
createRoot(document.getElementById('root')!).render(<QueryClientProvider client={client}><BrowserRouter><App/></BrowserRouter></QueryClientProvider>)
