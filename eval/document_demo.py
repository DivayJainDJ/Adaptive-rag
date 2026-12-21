"""Check the sample questions with real embeddings and local Ollama."""

from pathlib import Path
from tempfile import TemporaryDirectory

from src.rag.document_answers import document_answer
from src.rag.document_upload import upload_document

DATA = Path(__file__).resolve().parents[1] / "demo" / "data"
CASES = [
    ("sla-policy.txt", "Who must be notified about a confirmed SLA breach, and within how long?",
     ("on-call manager", "30 minutes")),
    ("sla-policy-prior.txt", "What was the notification deadline for a confirmed SLA breach?",
     ("60 minutes",)),
    ("sla-policy.txt", "Which vendor does the SLA Escalation Policy apply to?", ("orion vendor",)),
    ("vendor-register.txt", "What does Orion Vendor operate?", ("payments gateway",)),
    ("sla-policy.txt", "What is the employee lunch stipend?", ()),
    ("vendor-register.txt", "When does the Orion Vendor contract expire?", ()),
]


def main() -> None:
    with TemporaryDirectory(prefix="knowledgeops-demo-") as directory:
        library = Path(directory)
        ids = {}
        for filename in sorted({case[0] for case in CASES}):
            ids[filename] = upload_document(library, filename, (DATA / filename).read_bytes())["document"]["id"]

        answered = abstained = 0
        for filename, question, expected in CASES:
            result = document_answer(library, question, ids[filename])
            if expected:
                content = result["result"]["content"].casefold()
                passed = (
                    result["status"] == "answered"
                    and bool(result["citations"])
                    and all(term in content for term in expected)
                    and all(citation["source"] == filename for citation in result["citations"])
                )
                answered += passed
            else:
                passed = result["status"] == "no_support" and not result["citations"]
                abstained += passed
            print(f"{'PASS' if passed else 'FAIL'} | {filename} | {question}")
            if not passed:
                print(f"  {result['status']} | {result['result']['content']}")

    answerable = sum(bool(expected) for _, _, expected in CASES)
    print(f"Cited answers: {answered}/{answerable} | Correct abstentions: {abstained}/{len(CASES) - answerable}")
    if answered + abstained != len(CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
