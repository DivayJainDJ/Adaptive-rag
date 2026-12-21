"""Exact identifier retrieval, provenance, diagnostics and publication guards."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from eval.offline_check import FixtureEmbeddings
from src.knowledge.catalog import catalog, migrate_legacy
from src.rag import retriever_setup
from src.rag.document_upload import upload_document
from src.rag.optimized import exact_lookup
from src.rag.retrieval import Options, identifier_quality, requested_identifiers, retrieve


def main():
    assert requested_identifiers("What is datetime.MAXYEAR?") == ["datetime.MAXYEAR"]
    assert identifier_quality(".. data:: MAXYEAR\n\n   MAXYEAR is 9999.", ["datetime.MAXYEAR"])[:2] == (1, 1)
    assert identifier_quality("Different constants MAINYEAR and MAXYEARS.", ["datetime.MAXYEAR"])[0] == 0
    fact = exact_lookup({"id": 1, "question": "What is the value of datetime.MAXYEAR?", "sources": [1]},
                        {1: {"excerpt": ":const:" + chr(96) + "MAXYEAR" + chr(96) + " is 9999."}})
    assert fact and "9999" in fact.text
    with TemporaryDirectory() as temp, patch.object(
        retriever_setup, "get_embeddings", return_value=FixtureEmbeddings(),
    ):
        root = Path(temp)
        one, other = root / "one", root / "other"
        upload_document(one, "mentions.txt", b"The datetime.MAXYEAR constant often appears in tests.")
        definition = upload_document(one, "def.txt", b".. data:: MAXYEAR\n\nMAXYEAR is 9999.")["document"]["id"]
        upload_document(other, "other.txt", b"datetime.MAXYEAR is 7000.")
        options = Options(strategy="hybrid", top_k=1, evidence_trace=True)
        result = retrieve(one, "What is the value of datetime.MAXYEAR?", options)
        assert result["passages"][0]["document_id"] == definition
        assert result["evidence_trace"]["selected_top_k"][0]["source"] == "def.txt"
        assert all(row["source"] != "other.txt" for rows in result["evidence_trace"].values() for row in rows)
        assert retrieve(one, "What is the value of datetime.MAXYEAR?", options)["sparse_cache_hit"]
        with catalog(one) as db:
            migrate_legacy(one, db)
            db.execute("UPDATE documents SET deleted=1 WHERE id=?", (definition,))
        removed = retrieve(one, "What is the value of datetime.MAXYEAR?", options)
        assert not removed["sparse_cache_hit"]
        assert all(row["source"] != "def.txt" for rows in removed["evidence_trace"].values() for row in rows)
    print("Identifier definitions, literal values, cache scope, stage traces and deletion passed.")


if __name__ == "__main__":
    main()
