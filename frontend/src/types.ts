export type Basis = { id: string; name: string; description: string; document_count: number; statuses: Record<string, number> }
export type Extraction = { source?: string; state?: string; error?: string; methods?: string[]; ocr_ms?: number; scanned_pages?: number; table_count?: number; warnings?: string[] }
export type IndexJob = { id: string; status: string; progress: number; error: string | null; detail: string | null; extraction?: Extraction }
export type Chunking = { strategy: string; size: number; overlap: number; parent_size: number }
export type Doc = { id: string; base_id: string; name: string; display_name: string; status: string; file_type: string;
  source_url?: string; captured_at?: string; mime: string; version: number; pages: number | null; chunks: number; description: string; tags: string[];
  job: IndexJob | null; generation: string | null; extraction: Extraction | null; download_available: boolean; chunking: Chunking }
export type Metadata = { page?: number; row?: number; table_id?: string; extraction_method?: string; sheet?: string; section?: string; chunk_id?: string; source_url?: string; captured_at?: string }
export type Citation = { id: number; source: string; page?: number; excerpt: string; source_type?: string; url?: string; published?: string;
  document_id?: string; metadata?: Metadata } & Metadata
export type Passage = { source: string; context?: string; passage?: string; text?: string; metadata?: Metadata; document_id?: string; chunk_id?: string; excerpt?: string }
export type Preview = { extraction?: Extraction; passages: Passage[]; tables: { id: string; page?: number; sheet?: string; caption?: string;
  method: string; headers?: string[][]; rows: { number: number; cells: (string | null)[]; exact: boolean }[] }[] }
export type Answer = { content?: string; answer?: string; result?: { content: string }; status?: string; route?: string; initial_route?: string;
  citations?: Citation[]; passages?: Passage[]; retrieved_passages?: Citation[]; model_calls?: number; infrastructure_error?: string;
  explanation?: string[]; warnings?: string[]; reliability?: { status: string }; timings?: { node: string; ms: number }[];
  selected_context?: Citation[]; subqueries?: { query: string; passages?: Passage[]; inspection_candidates?: Passage[] }[];
  web_retrieval?: { provider?: string; warnings?: string[]; results?: WebResult[]; candidates?: WebResult[]; timings?: Record<string, number> };
  rewrites?: { stage: string; original: string; rewritten: string }[];
  usage?: { prompt_tokens: number; completion_tokens: number; observed_calls: number; total_calls: number } | null;
  graph_retrieval?: GraphTrace; relationships?: unknown; calculation?: unknown }
export type WebResult = { title?: string; source?: string; url?: string; excerpt?: string; snippet?: string }
export type Thread = { id: string; title: string; turns?: { id: number; question: string; response: Answer; feedback?: { verdict: string; note: string } | null }[] }
export type GraphEvidence = { id: string; source: string; page?: number; excerpt: string; document_id?: string; chunk: string }
export type GraphNode = GraphEvidence & { name: string; kind: string; aliases?: string[] }
export type GraphEdge = GraphEvidence & { label: string; source_id: string; target_id: string; reviewed: boolean }
export type GraphTrace = { status: string; nodes: GraphNode[]; relationships: GraphEdge[]; paths: string[][]; traversal_depth: number; graph_ms: number; truncated: boolean }
export type CsvTable = { id: string; name: string; columns: string[]; numeric_columns: string[]; row_count: number; preview?: unknown[] }
export type Case = { question: string; expected_answer?: string | null }
export type Dataset = { id: string; name: string; cases: Case[] }
export type Telemetry = { total_ms?: number; retrieval_ms?: number; model_calls?: number; status?: string; infrastructure_error?: string; pass?: boolean }
export type Run = { id: string; name: string; kind: string; state: string; total: number; model: string; error?: string; sources_changed?: boolean;
  rows?: (Telemetry & Case & { answer?: Answer; requested_policy?: string; normalized_exact_match?: boolean; manual_grade?: { verdict: string; notes: string } })[]; telemetry?: Telemetry[] }
export type Benchmark = { id: string; name: string; category: string; policy: string; summary: Record<string, unknown>; rows: Telemetry[]; infrastructure_failures?: number }
