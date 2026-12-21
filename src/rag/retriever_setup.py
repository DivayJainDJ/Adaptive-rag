"""Store each user's document passages in a private FAISS index."""

import fcntl
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

_store_lock = RLock()


@lru_cache(maxsize=1)
def get_embeddings():
    return FastEmbedEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class DeferredEmbeddings(Embeddings):
    def embed_query(self, text):
        return get_embeddings().embed_query(text)

    def embed_documents(self, texts):
        return get_embeddings().embed_documents(texts)


def get_vectorstore(library: Path) -> FAISS | None:
    snapshot = library / "passages.bin"
    if not snapshot.is_file():
        return None
    return FAISS.deserialize_from_bytes(
        snapshot.read_bytes(), DeferredEmbeddings(), allow_dangerous_deserialization=True,
    )


def add_passages(library: Path, passages: list[Document], ids: list[str], before_write=None) -> bool:
    library.mkdir(parents=True, exist_ok=True)
    with _store_lock, (library / ".faiss.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = get_vectorstore(library)
        if store is None:
            store = FAISS.from_documents(passages, get_embeddings(), ids=ids)
        else:
            existing = set(store.index_to_docstore_id.values())
            pending = [(passage, chunk_id) for passage, chunk_id in zip(passages, ids, strict=True)
                       if chunk_id not in existing]
            if not pending:
                return False
            new_passages, new_ids = map(list, zip(*pending))
            store.add_documents(new_passages, ids=new_ids)

        if before_write is not None:
            before_write()
        _write_snapshot(library, store)
        return True


def _write_snapshot(library: Path, store: FAISS) -> None:
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=library, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(store.serialize_to_bytes())
        temporary_path.replace(library / "passages.bin")
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def remove_stale_passages(library: Path, document_id: str, generation: str) -> None:
    with _store_lock, (library / ".faiss.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = get_vectorstore(library)
        if store is None:
            return
        obsolete = []
        for key in store.index_to_docstore_id.values():
            metadata = store.docstore.search(key).metadata
            if metadata["document_id"] == document_id and metadata.get("generation") != generation:
                obsolete.append(key)
        if obsolete:
            store.delete(obsolete)
            _write_snapshot(library, store)


def list_documents(library: Path) -> list[dict[str, str]]:
    store = get_vectorstore(library)
    if store is None:
        return []
    catalog = {}
    for chunk_id in store.index_to_docstore_id.values():
        passage = store.docstore.search(chunk_id)
        if isinstance(passage, Document):
            document_id = passage.metadata["document_id"]
            catalog[document_id] = {"id": document_id, "name": passage.metadata["source"]}
    return sorted(catalog.values(), key=lambda item: (item["name"].casefold(), item["id"]))
