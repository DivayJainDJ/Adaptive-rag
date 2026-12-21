import { useState, type FormEvent } from 'react'
import { FileText, Search, Upload } from 'lucide-react'
import { useQueryClient } from '@tanstack/react-query'
import { request, useRead } from './api'
import { Button } from './components/ui/button'
import { Input } from './components/ui/input'
import { Download, Empty, Field, Heading, human, Loading, Notice, useWorkspace } from './shared'
import type { Doc, Preview } from './types'

const running = (status: string) => ['queued', 'parsing', 'chunking', 'embedding', 'indexing'].includes(status)
const formats = ['pdf', 'txt', 'md', 'docx', 'csv', 'xlsx']
type Batch = { files: { filename: string; error?: string; duplicate?: boolean }[] }

export function Library() {
  const cache = useQueryClient()
  const { bases, selected } = useWorkspace()
  const [search, setSearch] = useState('')
  const [type, setType] = useState('')
  const [status, setStatus] = useState('')
  const [tag, setTag] = useState('')
  const [active, setActive] = useState('')
  const [view, setView] = useState<'list' | 'upload'>('list')
  const [error, setError] = useState<unknown>(null)
  const [busy, setBusy] = useState(false)
  const [batch, setBatch] = useState<Batch['files']>([])
  const docs = useRead<{ documents: Doc[] }>('/knowledge/documents', { search, file_type: type, status, tag }, {
    interval: data => data?.documents.some(doc => running(doc.status)) ? 1200 : false,
  })
  const rows = docs.data?.documents.filter(doc => selected.includes(doc.base_id)) ?? []
  const [dismissed, setDismissed] = useState(false)
  const chosen = rows.find(doc => doc.id === active)
  const refresh = () => cache.invalidateQueries({ predicate: e => String(e.queryKey[0]).startsWith('/knowledge/') })

  async function action(run: () => Promise<unknown>) {
    setBusy(true); setError(null)
    try { await run(); await refresh() } catch (cause) { setError(cause) } finally { setBusy(false) }
  }
  async function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const data = new FormData(form)
    await action(async () => {
      const result = await request<Batch>('/knowledge/documents/batch', { method: 'POST', body: data })
      setBatch(result.files); form.reset(); setDismissed(false)
      if (result.files.every(file => !file.error)) setView('list')
    })
  }
  return <section className="page library-page"><Heading title="Knowledge Library" detail="Manage source files and inspect extracted evidence." actions={<div className="actions">
    <Button onClick={() => setView(view === 'upload' ? 'list' : 'upload')}><Upload size={17}/>Upload files</Button>
  </div>}/>
    <Notice error={error ?? docs.error}/>
    {view === 'upload' && <form className="panel form-grid" onSubmit={upload}><h2>Upload documents</h2>
      <Field label="Destination"><select name="base_id" required defaultValue={selected[0]}>{bases.map(base => <option key={base.id} value={base.id}>{base.name}</option>)}</select></Field>
      <Field label="Files"><Input type="file" name="files" multiple required accept={formats.map(ext => '.' + ext).join(',')}/></Field>
      <div className="actions"><Button disabled={busy}>{busy ? 'Uploading…' : 'Queue files'}</Button><Button type="button" variant="ghost" onClick={() => setView('list')}>Close</Button></div>
    </form>}
    {!dismissed && batch.length > 0 && <div className="panel">{batch.map((file, index) => <p key={index}>{file.filename} — {file.error ?? (file.duplicate ? 'Already indexed' : 'Queued')}</p>)}
      <Button variant="ghost" onClick={() => setDismissed(true)}>Dismiss upload results</Button></div>}
    <div className="library-toolbar filter-bar">
      <label className="search"><Search size={17}/><Input aria-label="Search documents" placeholder="Search documents" value={search} onChange={e => setSearch(e.target.value)}/></label>
      <Field label="Format"><select value={type} onChange={e => setType(e.target.value)}><option value="">All formats</option>{formats.map(value => <option key={value} value={value}>{value.toUpperCase()}</option>)}</select></Field>
      <Field label="Status"><select value={status} onChange={e => setStatus(e.target.value)}><option value="">All statuses</option>{['queued','parsing','chunking','embedding','indexing','completed','failed','cancelled'].map(value => <option key={value}>{value}</option>)}</select></Field>
      <Field label="Tag"><Input value={tag} onChange={e => setTag(e.target.value)} placeholder="Any tag"/></Field>
    </div>
    <div className={chosen ? "library-results with-preview" : "library-results"}><div className="library-files">
    {docs.isPending ? <Loading/> : rows.length ? <div className="table-wrap"><table>
      <thead><tr><th>Document</th><th>Knowledge base</th><th>Status</th><th>Version</th><th>Chunks</th></tr></thead>
      <tbody>{rows.map(doc => <tr key={doc.id} className={active === doc.id ? 'selected-row' : ''}>
        <td><button className="file-button" onClick={() => setActive(active === doc.id ? '' : doc.id)}><FileText size={17}/>{doc.display_name}</button></td>
        <td>{bases.find(base => base.id === doc.base_id)?.name ?? doc.base_id}</td><td><span className={`status status-${doc.status}`}>{human(doc.status)}</span>
          {doc.job && running(doc.status) && <progress aria-label={doc.job.detail ?? doc.status} max={100} value={doc.job.progress}/>}</td>
        <td>{doc.version}</td><td>{doc.chunks}</td>
      </tr>)}</tbody></table></div> : <Empty title="No documents in this view">Upload a file or change the filters.
      {!docs.data?.documents.length && <><br/><Button variant="outline" disabled={busy} onClick={() => action(() => request('/rag/demo', { method: 'POST' }))}>Load sample files</Button></>}
    </Empty>}
    </div>{chosen && <Document key={chosen.id} doc={chosen} busy={busy} action={action} close={() => setActive('')}/>}</div>
  </section>
}

function Document({ doc, busy, action, close }: { doc: Doc; busy: boolean; action: (fn: () => Promise<unknown>) => void; close: () => void }) {
  const { bases } = useWorkspace()
  const [tab, setTab] = useState('Preview')
  const path = `/knowledge/documents/${doc.id}`
  const preview = useRead<Preview>(path + '/preview', undefined, { enabled: tab === 'Preview' && !!doc.generation })
  const report = doc.job?.extraction ?? doc.extraction
  return <div className="panel doc-panel">
    <header className="section-head"><div><h2>{doc.display_name}</h2><p>{doc.mime}{doc.pages !== null ? ` / ${doc.pages} pages` : ''} / Version {doc.version}</p></div>
      <div className="actions">{doc.download_available && <Download path={path + '/download'} filename={doc.name} label="Download"/>}<Button variant="ghost" onClick={close}>Close</Button></div></header>
    {doc.source_url && <p><a className="text-link" href={doc.source_url} target="_blank" rel="noreferrer">View captured website</a>{doc.captured_at && <span> / {new Date(doc.captured_at).toLocaleString()}</span>}</p>}
    {doc.job && <p className="muted" role="status">{doc.job.detail ?? human(doc.job.status)} / {doc.job.progress}%</p>}
    <Notice error={doc.job?.error}/>{report && <p className="muted">Methods: {report.methods?.join(', ') || '—'} / {report.table_count ?? 0} tables</p>}
    {report?.warnings?.map((detail, i) => <Notice key={i}>{detail}</Notice>)}
    <div className="tabs" aria-label="Document detail">{['Preview', 'Settings'].map(name => <Button key={name} variant="ghost" aria-pressed={tab === name} onClick={() => setTab(name)}>{name}</Button>)}</div>
    {tab === 'Preview' && <><Notice error={preview.error}/>{!doc.generation ? <Empty title="Waiting for indexed evidence"/> : preview.isPending ? <Loading/> :
      <><div className="preview-text">{preview.data?.passages.map((passage, i) => <details key={i} open={i === 0}><summary>Passage {i + 1}{passage.metadata?.page ? ` / Page ${passage.metadata.page}` : ''}{passage.metadata?.extraction_method ? ` / ${passage.metadata.extraction_method}` : ''}</summary><p className="excerpt">{passage.text}</p></details>)}</div>
       {preview.data?.tables.map(table => <details key={table.id} open><summary>{table.caption ?? table.id} / {table.method}</summary>
         <p className="muted">{table.page ? `Page ${table.page}` : table.sheet ?? table.id}{table.rows.some(row => !row.exact) ? ' / Review needed' : ''}</p>
         <div className="table-wrap"><table><thead>{table.headers?.map((head, i) => <tr key={i}><th scope="col">Row</th>{head.map((cell, j) => <th scope="col" key={j}>{cell}</th>)}</tr>)}</thead>
         <tbody>{table.rows.map(row => <tr key={row.number}><th scope="row">{row.number}</th>{row.cells.map((cell, i) => <td key={i}>{cell ?? ''}</td>)}</tr>)}</tbody></table></div>
       </details>)}</>}</>}
    {tab === 'Settings' && <><form className="form-grid" onSubmit={event => {
      event.preventDefault(); const form = new FormData(event.currentTarget)
      action(() => request(path, { method: 'PATCH', body: {
        display_name: form.get('display_name'), description: form.get('description'), base_id: form.get('base_id'),
        tags: String(form.get('tags')).split(',').map(value => value.trim()).filter(Boolean),
      } }))
    }}><Field label="Display name"><Input name="display_name" defaultValue={doc.display_name} required/></Field>
      <Field label="Description"><Input name="description" defaultValue={doc.description}/></Field>
      <Field label="Tags, comma separated"><Input name="tags" defaultValue={doc.tags.join(', ')}/></Field>
      <Field label="Move to knowledge base"><select name="base_id" defaultValue={doc.base_id}>{bases.map(base => <option key={base.id} value={base.id}>{base.name}</option>)}</select></Field>
      <Button disabled={busy}>Save document</Button></form>
      <details><summary>Index configuration</summary><form className="form-grid" onSubmit={event => {
        event.preventDefault(); const form = new FormData(event.currentTarget)
        action(() => request(path + '/reindex', { method: 'POST', body: {
          strategy: form.get('strategy'), size: Number(form.get('size')), overlap: Number(form.get('overlap')), parent_size: Number(form.get('parent_size')),
        } }))
      }}><Field label="Chunking strategy"><select name="strategy" defaultValue={doc.chunking.strategy}>{['recursive','token','section','parent_child'].map(value => <option key={value}>{value}</option>)}</select></Field>
        <Field label="Chunk size"><Input type="number" name="size" min={40} max={4000} defaultValue={doc.chunking.size}/></Field>
        <Field label="Chunk overlap"><Input type="number" name="overlap" min={0} max={1000} defaultValue={doc.chunking.overlap}/></Field>
        <Field label="Parent size"><Input type="number" name="parent_size" min={100} max={8000} defaultValue={doc.chunking.parent_size}/></Field>
        <Button disabled={busy || !doc.download_available}>Re-index document</Button></form></details>
    </>}
    <div className="actions">
      {doc.job && running(doc.status) && <Button variant="outline" disabled={busy} onClick={() => action(() => request(`/knowledge/jobs/${doc.job!.id}/cancel`, { method: 'POST' }))}>Cancel indexing</Button>}
      {doc.job && ['failed','cancelled'].includes(doc.status) && <Button variant="outline" disabled={busy} onClick={() => action(() => request(`/knowledge/jobs/${doc.job!.id}/retry`, { method: 'POST' }))}>Retry indexing</Button>}
      <Button variant="danger" disabled={busy} onClick={() => { if (window.confirm(`Delete ${doc.display_name}?`)) action(async () => { await request(path, { method: 'DELETE' }); close() }) }}>Delete document</Button>
    </div>
  </div>
}
