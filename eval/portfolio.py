"""Fixed synthetic portfolio benchmark. Run with local Ollama and cached FastEmbed."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

from src.rag.adaptive import AdaptiveRequest, run
from src.rag.document_upload import upload_document
from src.rag.retrieval import Options, retrieve
from src.llms.local import get_local_llm
from src.llms.runtime import model_request

FACTS = (
    ("backup retention", "21 days"), ("incident notice period", "35 minutes"),
    ("warehouse temperature", "14 degrees"), ("review interval", "8 weeks"),
    ("support opening time", "09:30"), ("minimum audit sample", "42 records"),
    ("equipment return deadline", "12 days"), ("shipping batch size", "25 units"),
    ("maximum guest passes", "3 passes"), ("password rotation exemption period", "70 days"),
)
GENERAL = (("What is the capital of France?", "Paris"), ("What is the chemical symbol for gold?", "Au"),
           ("What planet is known as the Red Planet?", "Mars"), ("What is the largest ocean?", "Pacific"),
           ("Who wrote Hamlet?", "Shakespeare"), ("What is the square root of 81?", "9"),
           ("Which animal is shown on the WWF logo?", "panda"), ("What gas do plants absorb during photosynthesis?", "carbon dioxide"),
           ("What is the capital of Italy?", "Rome"), ("What organ pumps blood?", "heart"))
WEB = (("What is the capital of Japan? Search the web.", "Tokyo", "Tokyo capital Japan"),
       ("Who wrote Pride and Prejudice? Search the web.", "Jane Austen", "Pride and Prejudice Jane Austen"),
       ("What year did Apollo 11 land on the Moon? Search the web.", "1969", "Apollo 11 1969"),
       ("What is the tallest mountain above sea level? Search the web.", "Everest", "Mount Everest tallest mountain"),
       ("Which language was created by Guido van Rossum? Search the web.", "Python", "Python Guido van Rossum"))
CASES = ([("document", f"According to the documents, what is the {label}?", value, f"policy-{i:02}.txt")
          for i, (label, value) in enumerate(FACTS)]
         + [("unsupported", f"According to the documents, what is the {name}?", None, None)
            for name in ("lunch stipend", "bike allowance", "parking rate", "hotel budget", "annual leave quota")]
         + [("general", question, value, None) for question, value in GENERAL]
         + [("web", question, value, terms) for question, value, terms in WEB])


def has_fact(content, expected):
    return bool(re.search(r"(?<!\w)" + re.escape(expected.casefold()) + r"(?!\w)", content.casefold()))


def evaluate(library, mode):
    rows = []
    for category, question, expected, reference in CASES:
        if mode != "adaptive" and category not in {"document", "unsupported"}:
            continue
        started = perf_counter()
        detail, error = {}, None
        calls = 0
        try:
            if mode == "adaptive":
                detail = run(library, AdaptiveRequest(query=question, web_enabled=category == "web",
                    public_search_terms=reference if category == "web" else None, retrieval=Options(top_k=6, evidence_trace=True)))
                content, status, citations = detail["content"], detail["status"], detail.get("citations", [])
                calls = detail["model_calls"]
                retrieved = [passage["source"] for stage in detail.get("subqueries", []) for passage in stage["passages"]]
            else:
                ranked = retrieve(library, question, Options(strategy="dense" if mode == "dense" else "hybrid",
                                                            top_k=6, rerank=mode == "hybrid"))
                passages = ranked["passages"]
                retrieved = [p["source"] for p in passages]
                evidence = "\n".join(f"{i}. {p['context']}" for i, p in enumerate(passages, 1))
                with model_request(26):
                    calls += 1
                    response = get_local_llm(timeout=22).invoke(
                        f"Answer from these excerpts only. Reply UNKNOWN when unsupported. Otherwise answer briefly and cite [number].\n{evidence}\nQuestion: {question}")
                content = response.text()
                status = "insufficient" if content.strip().upper().rstrip(".") == "UNKNOWN" else "answered"
                citations = [{"source": passages[i-1]["source"], "excerpt": passages[i-1]["context"]} for i in
                             map(int, re.findall(r"\[(\d+)\]", content)) if 1 <= i <= len(passages)]
        except Exception as exc:
            content, status, citations, retrieved, error = "", "error", [], [], type(exc).__name__
        latency = (perf_counter() - started) * 1000
        labels = {"general": {"direct"}, "web": {"web", "web_hybrid"},
                  "document": {"dense", "sparse", "hybrid", "rerank", "multi_query", "multi_step", "table"}}
        routed = detail.get("initial_route") in labels.get(category, labels["document"]) if mode == "adaptive" else None
        answer_ok = status == "answered" and has_fact(content, expected) if expected else status in {"insufficient", "no_support"}
        citation_ok = (bool(citations) and all(c.get("source") == reference for c in citations)
                       and any(has_fact(c.get("excerpt", ""), expected) for c in citations)) if category == "document" else (
                           bool(citations) and all(c.get("url") for c in citations) and
                           any(has_fact(c.get("excerpt", ""), expected) for c in citations) if category == "web" else None)
        # A single gold document per document case. Adaptive may attempt several retrievals.
        recall = reference in list(dict.fromkeys(retrieved))[:6] if category == "document" else None
        rows.append(dict(category=category, question=question, expected=expected, reference=reference,
                         content=content, status=status, route=detail.get("initial_route"), retrieved=retrieved,
                         correct=answer_ok, recall_at_6=recall, citation_correct=citation_ok, route_correct=routed,
                         model_calls=calls, latency_ms=latency, infrastructure_error=error or detail.get("infrastructure_error")))
        print(mode, len(rows), status, flush=True)
    return rows


def summary(rows):
    n = len(rows)
    times = sorted(row["latency_ms"] for row in rows)
    return {**{key: [sum(row[key] is True for row in rows), sum(row[key] is not None for row in rows)]
               for key in ("correct", "recall_at_6", "citation_correct", "route_correct")},
            "median_ms": median(times), "p95_ms": times[(95*n + 99)//100-1],
            "average_model_calls": mean(row["model_calls"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modes", nargs="+", choices=["dense", "hybrid", "adaptive"], default=["dense", "hybrid", "adaptive"])
    args = parser.parse_args()
    report = {"model": get_local_llm().model, "cases": CASES, "runs": {}}
    with TemporaryDirectory(prefix="knowledgeops-portfolio-") as directory:
        library = Path(directory)
        for i, (label, value) in enumerate(FACTS):
            upload_document(library, f"policy-{i:02}.txt", f"The {label} is {value}. Follow this internal policy.".encode())
        for mode in args.modes:
            rows = evaluate(library, mode)
            report["runs"][mode] = {"all": summary(rows), "document_and_unsupported": summary([
                row for row in rows if row["category"] in {"document", "unsupported"}]), "rows": rows}
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
