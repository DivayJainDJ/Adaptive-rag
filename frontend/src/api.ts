import { useMutation, useQuery } from '@tanstack/react-query'

let sessionRevision = 0
export function advanceSession() { sessionRevision += 1 }

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message) }
}
type Param = string | number | boolean | string[] | null | undefined
export function url(path: string, params: Record<string, Param> = {}) {
  const query = new URLSearchParams()
  Object.entries(params).forEach(([key, value]) => {
    if (value === undefined || value === null || value === '') return
    for (const item of Array.isArray(value) ? value : [value]) query.append(key, String(item))
  })
  return '/api' + path + (query.size ? '?' + query.toString() : '')
}
export async function request<T>(path: string, options: { method?: string; body?: unknown; params?: Record<string, Param>; signal?: AbortSignal; blob?: boolean } = {}): Promise<T> {
  const revision = sessionRevision
  const { method = 'GET', body, params, signal, blob } = options
  const form = body instanceof FormData
  const headers = { 'X-KnowledgeOps-Client': 'react', ...(body !== undefined && !form ? { 'Content-Type': 'application/json' } : {}) }
  const response = await fetch(url(path, params), { method, headers, credentials: 'same-origin', signal, cache: 'no-store',
    body: body === undefined ? undefined : form ? body : JSON.stringify(body) })
  if (!response.ok) {
    if (response.status === 401 && revision === sessionRevision && !path.startsWith('/auth/')) window.dispatchEvent(new Event('session-expired'))
    const data = await response.json().catch(() => ({})) as { detail?: string | { msg: string }[] | { message?: string; code?: string } }
    const reason = Array.isArray(data.detail) ? data.detail.map(row => row.msg).join(' ') :
      typeof data.detail === 'object' ? [data.detail.message, data.detail.code].filter(Boolean).join(' / ') : data.detail
    throw new ApiError(reason || (response.status >= 500 ? 'The backend could not complete this request.' : response.statusText), response.status)
  }
  return (blob ? response.blob() : response.json()) as Promise<T>
}

export function useRead<T>(path: string, params?: Record<string, Param>, { enabled = true, interval }: {
  enabled?: boolean; interval?: number | ((data: T | undefined) => number | false)
} = {}) {
  return useQuery({ queryKey: [path, params], queryFn: ({ signal }) => request<T>(path, { params, signal }),
    enabled, refetchInterval: typeof interval === 'function' ? query => interval(query.state.data) : interval })
}

export function useWrite<T = unknown>() {
  return useMutation({ mutationFn: (input: { path: string; body?: unknown; method?: string; signal?: AbortSignal }) =>
    request<T>(input.path, { method: input.method ?? 'POST', body: input.body, signal: input.signal }) })
}
export async function download(path: string, filename: string, params?: Record<string, Param>) {
  const blob = await request<Blob>(path, { params, blob: true })
  const link = document.createElement('a')
  const temporary = URL.createObjectURL(blob)
  link.href = temporary
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(temporary), 1000)
}
