"""Authorized dense, lexical and fused retrieval from a published workspace."""

import math
import os
import re
import unicodedata
from collections import Counter, OrderedDict
from functools import lru_cache
from json import loads
from pathlib import Path
from time import perf_counter
from threading import Lock
from typing import Literal

import numpy as np
from fastembed.rerank.cross_encoder import TextCrossEncoder
from pydantic import BaseModel, Field, model_validator

from src.knowledge.catalog import catalog, migrate_legacy, visible, base
from src.llms.local import get_local_llm
from src.rag.retriever_setup import get_vectorstore

WORD = re.compile(r"[^\W_]+(?:[-_./:@][^\W_]+)*", re.UNICODE)
BUDGET_TOKEN = re.compile(r"\w+|[^\w\s]")
DEFAULT_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"


class Filters(BaseModel):
    document_ids: list[str] | None = Field(default=None, max_length=60)
    knowledge_base_ids: list[str] | None = Field(default=None, max_length=30)
    file_types: list[str] = Field(default_factory=list, max_length=12)
    tags: list[str] = Field(default_factory=list, max_length=20)
    versions: list[int] = Field(default_factory=list, max_length=30)
    page_from: int | None = Field(default=None, ge=1)
    page_to: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def check_page_range(self):
        if self.page_from and self.page_to and self.page_from > self.page_to:
            raise ValueError("page_from must not exceed page_to")
        return self


class Options(BaseModel):
    strategy: Literal["dense", "sparse", "hybrid"] = "dense"
    top_k: int = Field(default=4, ge=1, le=20)
    dense_candidates: int = Field(default=20, ge=1, le=100)
    sparse_candidates: int = Field(default=20, ge=1, le=100)
    rrf_constant: int = Field(default=60, ge=1, le=1000)
    dense_weight: float = Field(default=1, gt=0, le=10)
    sparse_weight: float = Field(default=1, gt=0, le=10)
    bm25_k1: float = Field(default=1.2, gt=0, le=5)
    bm25_b: float = Field(default=.75, ge=0, le=1)
    rerank: bool = False
    evidence_trace: bool = False
    rerank_candidates: int = Field(default=16, ge=1, le=50)
    reranker_model: str | None = Field(default=None, max_length=150)
    multi_query: bool = False
    dynamic_top_k: bool = False
    context_budget: int | None = Field(default=None, ge=32, le=16_000)
    filters: Filters = Field(default_factory=Filters)


def terms(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    words = WORD.findall(normalized)
    return [term for word in words for term in dict.fromkeys([word, *re.split(r"[-_./:@]", word)])]


QUALIFIED = re.compile(r"(?<![\w.])(?:[A-Za-z_][A-Za-z0-9_]{1,}\.)+[A-Za-z_][A-Za-z0-9_]+(?![\w.])")
BARE_NAME = re.compile(r"\x60([A-Za-z_][A-Za-z0-9_]+)\x60|\b([A-Z][A-Z0-9_]{3,})\b")


def requested_identifiers(query):
    # Case and spelling matter for code identifiers. A documented bare symbol
    # can match a qualified request, but does not outrank a complete qualifier.
    names = set(QUALIFIED.findall(query))
    names.update(first or second for first, second in BARE_NAME.findall(query))
    return sorted(name for name in names if not any(other.endswith("." + name) for other in names))


def identifier_quality(text, identifiers):
    coverage, definitions, qualified = 0, 0, 0
    for name in identifiers:
        short = name.rsplit(".", 1)[-1]
        full_pattern = rf"(?<![\w.]){re.escape(name)}(?![\w.]\w|\w)"
        short_pattern = rf"(?<![\w.]){re.escape(short)}(?!\w)"
        if re.search(full_pattern, text):
            coverage += 1
            qualified += int(name != short)
        elif re.search(short_pattern, text):
            coverage += 1
        else:
            continue
        directive = rf"\.\.\s+(?:data|function|attribute|method|classmethod|class)::\s+(?:[\w.]*\.)?{re.escape(short)}(?!\w)"
        definition = rf"(?:{full_pattern}|{short_pattern})(?:[\x60*]+)?\s+(?:is|equals|returns?|denotes|means)\b"
        definitions += int(bool(re.search(directive, text, re.M) or re.search(definition, text)))
    return coverage, definitions, qualified


def ranked_identifiers(ranking, chunks, identifiers):
    if not identifiers:
        return ranking
    by_key = {key: score for key, score in ranking}
    preferred = [(key, identifier_quality(doc.page_content, identifiers)) for key, doc in chunks.items()]
    preferred = [(key, strength) for key, strength in preferred if strength[0]]
    preferred.sort(key=lambda item: (item[1], by_key.get(item[0], 0)), reverse=True)
    promoted = {key for key, _ in preferred}
    return [(key, by_key.get(key, 0.0)) for key, _ in preferred] + [
        (key, score) for key, score in ranking if key not in promoted
    ]


def token_count(text):
    return len(BUDGET_TOKEN.findall(text))


class BM25:
    def __init__(self, passages):
        self.terms = {key: Counter(terms(text)) for key, text in passages.items()}
        self.length = {key: sum(counts.values()) for key, counts in self.terms.items()}
        self.average = sum(self.length.values()) / max(len(self.length), 1) or 1
        self.postings = {}
        for key, counts in self.terms.items():
            for term, frequency in counts.items():
                self.postings.setdefault(term, []).append((key, frequency))

    def search(self, query, k1, b):
        scores = Counter()
        for term in sorted(set(terms(query))):
            posting = self.postings.get(term, [])
            frequency = len(posting)
            idf = math.log1p((len(self.terms) - frequency + .5) / (frequency + .5))
            for key, count in posting:
                denominator = count + k1 * (1 - b + b * self.length[key] / self.average)
                scores[key] += idf * count * (k1 + 1) / denominator
        return sorted(scores.items(), key=lambda candidate: (-candidate[1], candidate[0]))


_sparse_cache = OrderedDict()
_sparse_lock = Lock()


def sparse_index(library, chunks):
    # Chunk IDs are immutable within published generations; moves and deletions
    # change this authorized key set. Include the directory to isolate users.
    signature = (library.resolve(), tuple(chunks))
    with _sparse_lock:
        if signature in _sparse_cache:
            _sparse_cache.move_to_end(signature)
            return _sparse_cache[signature], True
    fresh = BM25({key: doc.page_content for key, doc in chunks.items()})
    with _sparse_lock:
        _sparse_cache[signature] = fresh
        while len(_sparse_cache) > 2:
            _sparse_cache.popitem(last=False)
    return fresh, False


def reciprocal_rank(rankings, constant):
    scores = Counter()
    for ranking, weight in rankings:
        for rank, (key, _) in enumerate(ranking, 1):
            scores[key] += weight / (constant + rank)
    return scores


@lru_cache(maxsize=2)
def reranker(model_name):
    return TextCrossEncoder(model_name=model_name, threads=2, lazy_load=False)


class Variations(BaseModel):
    queries: list[str] = Field(max_length=2)


def alternatives(query):
    model = get_local_llm(timeout=8)
    if "cloud" in model.model.lower():
        raise ValueError("Expansion requires a local model.")
    response = model.with_structured_output(Variations, method="json_schema").invoke(
        "Generate up to two short alternative search queries for this question. "
        "Preserve exact identifiers and numeric constraints. Return only the queries.\n" + query
    )
    return response.queries


def authorized_rows(library, filters):
    with catalog(library) as db:
        migrate_legacy(library, db)
        for base_id in filters.knowledge_base_ids or []:
            base(db, base_id)
        return {
            row["id"]: dict(row) for row in db.execute(
                "SELECT id, generation, base_id, version, tags, name FROM documents "
                "WHERE deleted=0 AND generation IS NOT NULL"
            )
            if (filters.knowledge_base_ids is None or row["base_id"] in filters.knowledge_base_ids)
            and (filters.document_ids is None or row["id"] in filters.document_ids)
            and (not filters.file_types or Path(row["name"]).suffix[1:].lower() in
                 {value.lower().lstrip(".") for value in filters.file_types})
            and (not filters.versions or row["version"] in filters.versions)
            and {tag.casefold() for tag in filters.tags} <= {tag.casefold() for tag in loads(row["tags"])}
        }


def accessible_chunks(store, rows, filters):
    generations = {key: row["generation"] for key, row in rows.items()}
    result = {}
    if store is not None:
        for key in store.index_to_docstore_id.values():
            doc = store.docstore.search(key)
            if not visible(doc.metadata, generations):
                continue
            page = doc.metadata.get("page")
            if filters.page_from and (not page or page < filters.page_from):
                continue
            if filters.page_to and (not page or page > filters.page_to):
                continue
            result[key] = doc
    return result


def dense_search(store, query, accessible, limit):
    vector = np.asarray([store.embeddings.embed_query(query)], dtype=np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Invalid embedding")
    if store._normalize_L2:
        import faiss

        faiss.normalize_L2(vector)
    distances, indices = store.index.search(vector, store.index.ntotal)
    return [(key, float(score)) for score, index in zip(distances[0], indices[0])
            if index >= 0 and (key := store.index_to_docstore_id[index]) in accessible][:limit]


def trim_context(candidates, limit, budget):
    result, used, parent_ids, excerpts = [], 0, set(), []
    for item in candidates:
        meta = item["metadata"]
        parent = meta.get("parent_id")
        if parent and parent in parent_ids:
            continue
        text = meta.get("parent_text", item["passage"])
        if budget is not None:
            if any(text in prior for prior in excerpts):
                continue
            if excerpts:
                prior = excerpts[-1]
                overlap = next((length for length in range(min(300, len(text), len(prior)), 29, -1)
                                if prior.endswith(text[:length]) and text[length - 1:length].isspace()), 0)
                text = text[overlap:].lstrip()
            if used + token_count(text) > budget:
                child = item["passage"]
                if child != text and used + token_count(child) <= budget and not any(child in p for p in excerpts):
                    text = child
                else:
                    continue
        used += token_count(text)
        result.append({**item, "context": text,
                       "metadata": {key: value for key, value in meta.items() if key != "parent_text"}})
        excerpts.append(text)
        if parent:
            parent_ids.add(parent)
        if len(result) >= limit:
            break
    return result, used


def table_lookup(library, query, filters):
    from src.rag.table_evidence import exact_cells
    rows = authorized_rows(library, filters)
    store = get_vectorstore(library) if rows else None
    return exact_cells(accessible_chunks(store, rows, filters), query)


def retrieve(library, query, options=None):
    options = options or Options()
    started = perf_counter()
    rows = authorized_rows(library, options.filters)
    store = get_vectorstore(library) if rows else None
    chunks = accessible_chunks(store, rows, options.filters)
    timing = {"scope_ms": (perf_counter() - started) * 1000}
    warnings = []
    queries = [query]
    if chunks and options.multi_query:
        start = perf_counter()
        try:
            for item in alternatives(query)[:2]:
                clean = item.strip()[:500]
                if clean and clean.casefold() not in {q.casefold() for q in queries}:
                    queries.append(clean)
        except Exception:
            warnings.append("Query expansion unavailable; used the original question.")
        timing["multi_query_ms"] = (perf_counter() - start) * 1000

    start = perf_counter()
    sparse, cache_hit = sparse_index(library, chunks) if options.strategy != "dense" else (None, False)
    timing["sparse_build_ms"] = (perf_counter() - start) * 1000
    records = {}
    rankings = []
    trace = {}
    identifiers = requested_identifiers(query)

    def capture(name, keys):
        if options.evidence_trace:
            hits = trace.setdefault(name, {})
            for key in keys:
                if key not in hits:
                    doc = chunks[key]
                    hits[key] = {"chunk_id": key, "source": doc.metadata["source"],
                                 "page": doc.metadata.get("page"), "passage": doc.page_content}

    for variant in queries if chunks else []:
        methods = []
        if options.strategy != "sparse":
            start = perf_counter()
            try:
                dense = dense_search(store, variant, chunks, options.dense_candidates)
                capture("dense_pool", (key for key, _ in dense))
                methods.append(("dense", dense, options.dense_weight))
            except Exception:
                if "Dense query embedding unavailable." not in warnings:
                    warnings.append("Dense query embedding unavailable.")
            timing["dense_ms"] = timing.get("dense_ms", 0) + (perf_counter() - start) * 1000
        if sparse is not None:
            start = perf_counter()
            lexical = sparse.search(variant, options.bm25_k1, options.bm25_b)
            capture("bm25_pool", (key for key, _ in lexical[:options.sparse_candidates]))
            candidates = ranked_identifiers(lexical, chunks, identifiers)[:options.sparse_candidates]
            capture("sparse_pool", (key for key, _ in candidates))
            methods.append(("sparse", candidates, options.sparse_weight))
            timing["sparse_ms"] = timing.get("sparse_ms", 0) + (perf_counter() - start) * 1000
        for method, ranking, weight in methods:
            rankings.append((ranking, weight))
            for rank, (key, score) in enumerate(ranking, 1):
                records.setdefault(key, []).append({"method": method, "query": variant, "rank": rank,
                                                     "score": score, "score_kind": "squared_l2" if method == "dense" else "bm25"})

    start = perf_counter()
    fused = options.strategy == "hybrid" or len(queries) > 1
    scores = reciprocal_rank(rankings, options.rrf_constant) if fused else {}
    keys = sorted(scores, key=lambda key: (-scores[key], key)) if fused else list(records)
    from src.rag.table_evidence import rank_rows
    table_keys = rank_rows(query, chunks)
    for key in table_keys:
        if key not in records:
            records[key] = []
            keys.append(key)
    capture("fusion_pool", keys[:max(options.top_k, options.dense_candidates, options.sparse_candidates)])
    capture("fused_top_k", keys[:options.top_k])
    candidates = []
    for key in keys:
        doc = chunks[key]
        meta = dict(doc.metadata)
        row = rows[meta["document_id"]]
        meta.update({"knowledge_base_id": row["base_id"], "document_version": row["version"], "chunk_id": key})
        candidates.append({
            "chunk_id": key, "document_id": row["id"], "source": row["name"],
            "knowledge_base_id": row["base_id"], "document_version": row["version"],
            "passage": doc.page_content, "metadata": meta, "ranks": records[key],
            "fusion_score": scores.get(key), "reranking_score": None,
        })
    timing["fusion_ms"] = (perf_counter() - start) * 1000
    reranker_name = options.reranker_model or os.getenv("RERANKER_MODEL") or DEFAULT_RERANKER
    if candidates and options.rerank:
        start = perf_counter()
        try:
            window = candidates[:options.rerank_candidates]
            values = list(reranker(reranker_name).rerank(query, [row["passage"] for row in window], batch_size=8))
            if len(values) != len(window) or not all(math.isfinite(float(score)) for score in values):
                raise ValueError("Invalid reranker output")
            for row, score in zip(window, values, strict=True):
                row["reranking_score"] = float(score)
            candidates = sorted(window, key=lambda row: -row["reranking_score"]) + candidates[len(window):]
        except Exception:
            warnings.append("Cross-encoder unavailable; kept the retrieval ranking.")
        timing["rerank_ms"] = (perf_counter() - start) * 1000
    capture("reranked_top_k", (row["chunk_id"] for row in candidates[:options.top_k]))
    if identifiers and options.strategy != "dense":
        candidates.sort(key=lambda row: identifier_quality(row["passage"], identifiers), reverse=True)
    table_rank = {key: i for i, key in enumerate(table_keys)}
    candidates.sort(key=lambda row: table_rank.get(row["chunk_id"], len(table_rank)))
    capture("selected_top_k", (row["chunk_id"] for row in candidates[:options.top_k]))
    start = perf_counter()
    limit = options.top_k
    if options.dynamic_top_k and candidates:
        words = len(terms(query))
        targets = [len({item["method"] for item in row["ranks"]}) for row in candidates]
        agreement = len(targets) > 1 and targets[0] > targets[1]
        limit = min(limit, len(candidates), 2 if words <= 5 and agreement else max(2, words // 2))
    passages, count = trim_context(candidates, limit, options.context_budget)
    timing["context_ms"] = (perf_counter() - start) * 1000
    timing["total_ms"] = (perf_counter() - started) * 1000
    return {"passages": passages, "queries": queries, "options": options.model_dump(),
            "selected_top_k": limit, "authorized_passages": len(chunks), "candidate_count": len(candidates),
            "context_tokens": count, "timings": timing, "warnings": warnings,
            "sparse_cache_hit": cache_hit,
            **({"evidence_trace": {name: list(staged.values()) for name, staged in trace.items()}}
               if options.evidence_trace else {}),
            **({"inspection_candidates": [
                {"chunk_id": row["chunk_id"], "source": row["source"], "page": row["metadata"].get("page"),
                 "ranks": row["ranks"], "fusion_score": row["fusion_score"],
                 "reranking_score": row["reranking_score"]}
                for row in candidates[:24]
            ]} if options.evidence_trace else {}),
            "reranker_model": reranker_name if options.rerank else None}
