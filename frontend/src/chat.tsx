import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ArrowUp, BookOpen, Globe, MessageSquare, Plus, Square, Trash2 } from 'lucide-react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useQueryClient } from '@tanstack/react-query'
import { Button } from './components/ui/button'
import { Input } from './components/ui/input'
import { request, useRead } from './api'
import { AnswerView, Empty, Field, Heading, Loading, Notice, useWorkspace } from './shared'
import type { Answer, Thread } from './types'

const modes = [['auto', 'Automatic'], ['documents', 'Documents'], ['web', 'Web']] as const

export function Chat() {
  const { threadId } = useParams()
  const navigate = useNavigate()
  const cache = useQueryClient()
  const { selected } = useWorkspace()
  const threads = useRead<{ conversations: Thread[] }>('/conversations')
  const detail = useRead<Thread>(`/conversations/${threadId}`, undefined, { enabled: !!threadId })
  const [query, setQuery] = useState('')
  const [grounding, setGrounding] = useState('auto')
  const [terms, setTerms] = useState('')
  const [web, setWeb] = useState(false)
  const [previous, setPrevious] = useState(false)
  const [pending, setPending] = useState(false)
  const [live, setLive] = useState<{ id: string; question: string; answer: Answer } | null>(null)
  const [submitted, setSubmitted] = useState('')
  const [error, setError] = useState<unknown>(null)
  const controller = useRef<AbortController | null>(null)
  const composer = useRef<HTMLTextAreaElement>(null)
  useEffect(() => () => controller.current?.abort(), [])
  const publicMode = grounding === 'web' || (grounding === 'auto' && web)

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!query.trim() || pending) return
    const question = query.trim()
    const signal = new AbortController()
    controller.current = signal
    setPending(true); setSubmitted(question); setError(null)
    let id = threadId
    try {
      if (!id) {
        const thread = await request<Thread>('/conversations', { method: 'POST', body: { title: question.slice(0, 80) }, signal: signal.signal })
        id = thread.id
        await cache.invalidateQueries({ queryKey: ['/conversations'] })
        navigate(`/chat/${id}`, { replace: true })
      }
      const answer = await request<Answer>(`/conversations/${id}/turns`, { method: 'POST', signal: signal.signal, body: {
        query: question, grounding, knowledge_base_ids: selected, use_previous_question: previous,
        web_enabled: publicMode, public_search_terms: publicMode ? terms.trim() : null,
        retrieval: { evidence_trace: true },
      } })
      setLive({ id, question, answer }); setQuery('')
      await cache.invalidateQueries({ queryKey: [`/conversations/${id}`] })
    } catch (cause) {
      setError(signal.signal.aborted ? 'Stopped waiting. A submitted question may still finish on the server.' : cause)
    } finally { controller.current = null; setSubmitted(''); setPending(false) }
  }

  async function remove(id: string) {
    if (!window.confirm('Delete this conversation?')) return
    try {
      await request(`/conversations/${id}`, { method: 'DELETE' })
      if (id === threadId) navigate('/chat')
      setLive(null)
      await cache.invalidateQueries({ queryKey: ['/conversations'] })
    } catch (cause) { setError(cause) }
  }

  const turns = detail.data?.turns ?? []
  const [historyOpen, setHistoryOpen] = useState(false)
  return <div className={`chat-layout ${historyOpen ? "show-history" : ""}`}>
    <section className="chat-main"><Heading title="Adaptive chat" actions={<div className="actions">
        <Button className="history-toggle" variant="outline" aria-expanded={historyOpen} onClick={() => setHistoryOpen(!historyOpen)}>History</Button>
      </div>}/>
      <div className="conversation" aria-label="Conversation">
        <Notice error={detail.error}/>
        {threadId && detail.isPending && <Loading>Loading conversation…</Loading>}
        {!threadId && !pending && <div className="chat-start"><span className="start-icon"><MessageSquare size={24}/></span><h2>What would you like to know?</h2><div className="start-actions">
            <Button type="button" variant="outline" onClick={() => { setGrounding('documents'); composer.current?.focus() }}><BookOpen size={16}/>Use documents</Button>
            <Button type="button" variant="outline" onClick={() => { setGrounding('web'); composer.current?.focus() }}><Globe size={16}/>Search the web</Button>
          </div></div>}
        {turns.map((turn, index) => <article className="turn" key={turn.id}><p className="question">{turn.question}</p>
          <AnswerView answer={live && live.id === threadId && index === turns.length - 1 && live.question === turn.question ? live.answer : turn.response}/>
        </article>)}
        {live && live.id === threadId && turns.at(-1)?.question !== live.question && <article className="turn"><p className="question">{live.question}</p><AnswerView answer={live.answer}/></article>}
        {pending && <article className="turn"><p className="question">{submitted}</p><Loading>Retrieving evidence and preparing the answer…</Loading></article>}
      </div>
      <form className="composer" onSubmit={submit}>
        <div className="composer-fields"><Field label="Sources"><select aria-label="Sources" value={grounding} onChange={e => setGrounding(e.target.value)}>{modes.map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></Field>

          {grounding === 'auto' && <label className="check"><input type="checkbox" checked={web} onChange={e => setWeb(e.target.checked)}/>Allow web</label>}
          {threadId && <label className="check"><input type="checkbox" checked={previous} onChange={e => setPrevious(e.target.checked)}/>Use previous question</label>}
        </div>
        {publicMode && <div className="row"><Field label="Public search terms"><Input required maxLength={240} value={terms} onChange={e => setTerms(e.target.value)} placeholder="Only these terms are sent to the provider"/></Field>
        </div>}
        <Notice error={error}/>
        <div className="composer-input"><textarea ref={composer} aria-label="Ask a question" placeholder="Ask about your sources…" required maxLength={500} rows={2} value={query} onChange={e => setQuery(e.target.value)}/>
          {pending ? <Button type="button" variant="outline" aria-label="Stop waiting" size="icon" onClick={() => controller.current?.abort()}><Square size={16}/></Button> :
            <Button aria-label="Send question" title="Send question" size="icon" disabled={!query.trim()}><ArrowUp size={20}/></Button>}</div>
      </form>
    </section>
    <aside className="chat-history"><div className="history-head"><h2>Conversations</h2><Button asChild variant="ghost" size="icon"><Link aria-label="New conversation" title="New conversation" to="/chat"><Plus size={18}/></Link></Button></div>

      {threads.isPending && <Loading/>}<Notice error={threads.error}/>
      <div className="thread-list">{threads.data?.conversations.map(thread => <div className={thread.id === threadId ? 'thread active' : 'thread'} key={thread.id}>
        <Link to={`/chat/${thread.id}`} title={thread.title}>{thread.title}</Link>
        <Button aria-label={`Delete ${thread.title}`} variant="ghost" size="icon" disabled={pending} onClick={() => void remove(thread.id)}><Trash2 size={14}/></Button>
      </div>)}</div>{threads.data?.conversations.length === 0 && <Empty title="No conversations yet">Your questions will appear here.</Empty>}
    </aside>

  </div>
}
