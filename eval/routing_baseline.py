"""Measure fixed routing baselines and their top-four evidence coverage."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.rag.document_upload import upload_document
from src.rag.retrieval import Options, retrieve

FIXTURE = Path(__file__).with_name("routing_cases.json")


def fixture():
    return json.loads(FIXTURE.read_text())


def seed(library):
    return {name: upload_document(library, name, text.encode())["document"]["id"]
            for name, text in fixture()["corpus"].items()}


def main():
    with TemporaryDirectory() as root:
        library = Path(root)
        seed(library)
        results = {}
        for strategy in ("dense", "hybrid"):
            rows = []
            for case in fixture()["cases"]:
                trace = retrieve(library, case["query"], Options(strategy=strategy, top_k=4))
                sources = [hit["source"] for hit in trace["passages"]]
                rows.append({"id": case["id"], "split": case["split"], "route_correct": strategy in case["accepted"],
                             "required_sources": case["sources"], "retrieved": sources,
                             "evidence_covered": set(case["sources"]) <= set(sources) if case["sources"] else None,
                             "retrieval_ms": trace["timings"]["total_ms"]})
            results[strategy] = rows
            print(strategy, {split: sum(row["route_correct"] for row in rows if row["split"] == split)
                             for split in ("dev", "heldout")})
    FIXTURE.with_name("routing_baseline.json").write_text(json.dumps({
        "fixture": FIXTURE.name, "embedding": "sentence-transformers/all-MiniLM-L6-v2", "top_k": 4,
        "model_based_evidence_gate": False, "results": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
