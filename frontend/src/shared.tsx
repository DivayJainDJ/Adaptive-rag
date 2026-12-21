import { createContext, useContext, useState, type ReactNode } from 'react'
import { AlertCircle, ArrowDownToLine, BookOpen, Copy, ExternalLink, LoaderCircle } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Button } from './components/ui/button'
import { download } from './api'
import type { Answer, Basis, Citation } from './types'

export const Workspace = createContext<{ bases: Basis[]; selected: string[] }>({ bases: [], selected: [] })
export const useWorkspace = () => useContext(Workspace)
export const human = (value?: string) => (value ?? '—').replaceAll('_', ' ')
export function Field({ label, children }: { label: string; children: ReactNode }) {
  return <label className="field"><span>{label}</span>{children}</label>
}
export function Heading({ title, detail, actions }: { title: string; detail?: string; actions?: ReactNode }) {
  return <header className="heading"><div><h1>{title}</h1>{detail && <p>{detail}</p>}</div>{actions}</header>
}
export function Notice({ error, children }: { error?: unknown; children?: ReactNode }) {
  if (!error && !children) return null
  return <div className={error ? 'notice error' : 'notice'} role={error ? 'alert' : 'status'}>
    {error ? <><AlertCircle size={17}/>{error instanceof Error ? error.message : String(error)}</> : children}
  </div>
}
export function Loading({ children = 'Loading…' }: { children?: ReactNode }) {
  return <div className="loading" role="status"><span className="loading-label"><LoaderCircle className="spin" size={17}/>{children}</span><span className="loading-skeleton" aria-hidden="true"><i/><i/></span></div>
}
export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="empty"><BookOpen size={22}/><strong>{title}</strong>{children && <p>{children}</p>}</div>
}
export function Download({ path, filename, label, params }: { path: string; filename: string; label: string; params?: Record<string, string> }) {
  const [error, setError] = useState<unknown>(null)
  const [pending, setPending] = useState(false)
  return <><Button type="button" variant="outline" disabled={pending} onClick={async () => {
    setPending(true); setError(null)
    try { await download(path, filename, params) } catch (cause) { setError(cause) } finally { setPending(false) }
  }}><ArrowDownToLine size={15}/>{pending ? 'Preparing…' : label}</Button><Notice error={error}/></>
}
export function CitationList({ citations = [] }: { citations?: Citation[] }) {
  if (!citations.length) return null
  return <div className="sources"><h3>Sources</h3>{citations.map((cite, index) => <details key={`${cite.id}-${index}`}>
    <summary><span className="source-number">{cite.id}</span><span>{cite.source}</span><small>{cite.source_type === 'web' ? 'Web' : 'Document'}{cite.page ? ` / Page ${cite.page}` : ''}</small></summary>
    {(cite.metadata?.table_id || cite.table_id) && <p className="muted">{cite.metadata?.table_id || cite.table_id} / Row {cite.metadata?.row ?? cite.row}</p>}
    <p className="excerpt">{cite.excerpt}</p>{cite.published && <p className="muted">Published {cite.published}</p>}
    {(cite.url || cite.metadata?.source_url) && /^https?:\/\//i.test((cite.url || cite.metadata?.source_url)!) && <a className="text-link" href={cite.url || cite.metadata?.source_url} target="_blank" rel="noreferrer">Open source <ExternalLink size={14}/></a>}
    {cite.document_id && <Download path={`/knowledge/documents/${cite.document_id}/download`} filename={cite.source} label="Download document"/>}
  </details>)}</div>
}
export function Data({ data }: { data: unknown }) {
  return data === undefined || data === null ? null : <pre className="data">{JSON.stringify(data, null, 2)}</pre>
}
export function AnswerView({ answer, inspector = true }: { answer: Answer; inspector?: boolean }) {
  const [copied, setCopied] = useState(false)
  const [copyError, setCopyError] = useState<unknown>(null)
  const content = answer.content ?? answer.result?.content ?? answer.answer
  return <div className="answer">
    {answer.status && !['answered', 'ok'].includes(answer.status) && <Notice><strong>{human(answer.status)}</strong>{answer.infrastructure_error ? human(answer.infrastructure_error) : ''}</Notice>}
    {content && <div className="markdown"><ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml components={{
      img: ({ alt }) => <span>{alt}</span>,
      a: ({ href, children }) => href && /^https?:\/\//i.test(href)
        ? <a href={href} target="_blank" rel="noreferrer">{children}</a> : <span>{children}</span>,
    }}>{content}</ReactMarkdown></div>}
    {answer.passages?.map((passage, i) => <details key={i}><summary>{passage.source}{passage.metadata?.page ? ` / Page ${passage.metadata.page}` : ''}</summary><p className="excerpt">{passage.context ?? passage.passage ?? passage.text ?? passage.excerpt}</p></details>)}
    <CitationList citations={answer.citations}/>
    {answer.calculation !== undefined && <details><summary>Calculation</summary><Data data={answer.calculation}/></details>}
    {content && <div className="answer-meta">
      {content && <Button variant="ghost" type="button" onClick={async () => {
        try { await navigator.clipboard.writeText(content); setCopied(true) } catch (error) { setCopyError(error) }
      }}><Copy size={14}/>{copied ? 'Copied' : 'Copy answer'}</Button>}
    </div>}
    <Notice error={copyError}/>
    {answer.reliability?.status && <p className="muted">Evidence support: {human(answer.reliability.status)}</p>}
    {inspector && <EvidenceDetails answer={answer}/>}

  </div>
}

export function EvidenceDetails({ answer }: { answer: Answer }) {
  return (answer.timings || answer.retrieved_passages || answer.web_retrieval) && <details className="inspector">
      <summary>Route and evidence</summary>
      <p>{answer.initial_route && answer.initial_route !== answer.route ? `${human(answer.initial_route)} → ` : ''}{human(answer.route)}</p>
      {answer.explanation?.map(text => <p key={text}>{text}</p>)}
      {answer.reliability && <p>Verification: {human(answer.reliability.status)}</p>}
      {answer.warnings?.map(text => <Notice key={text}>{text}</Notice>)}
      <CitationList citations={answer.selected_context ?? answer.retrieved_passages}/>
      {answer.subqueries?.map((stage, i) => <details key={i}><summary>{stage.query}</summary><Data data={stage.inspection_candidates ?? stage.passages}/></details>)}
      {answer.web_retrieval && <details open><summary>Web retrieval</summary><Data data={answer.web_retrieval}/></details>}
      {answer.model_calls !== undefined && <p>{answer.model_calls} model calls</p>}
      {!!answer.rewrites?.length && <details><summary>Query rewrites</summary>
        <ol className="simple-list">{answer.rewrites.map((rewrite, index) => <li key={index}>{rewrite.original} → {rewrite.rewritten} ({rewrite.stage})</li>)}</ol>
      </details>}
      {answer.timings && <details><summary>Execution trace</summary><ol className="execution-trace">{answer.timings.map((step, i) =>
        <li key={i}><span>{human(step.node)}</span><span>{step.ms.toFixed(1)} ms</span></li>)}</ol></details>}
      <p className="muted">{answer.usage ? `Recorded tokens: ${answer.usage.prompt_tokens} input / ${answer.usage.completion_tokens} output (${answer.usage.observed_calls}/${answer.usage.total_calls} calls report counts)` : 'Provider token counts unavailable.'}</p>
    </details>
}
