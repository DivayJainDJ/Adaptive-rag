"""Deterministic checks for scope, table structure, citation binding, and partial answers."""
from src.rag.adaptive import focused_finalize
from src.rag.evidence import aligned_table
from src.rag.optimized import Fact, FocusedDraft, exact_lookup, split_question, validate_facts
from src.rag.verification import ClaimInput, Verdict, Verdicts, verify_claims


def cite(key, excerpt):
    return {"id": key, "source": "guide.txt", "excerpt": excerpt, "metadata": {}}


def main():
    assert split_question("What are the values of device.LOWER and device.UPPER?") == [
        "What are the values of device.LOWER?", "What are the values of device.UPPER?"]
    assert len(split_question("What is the difference between device.LOWER and device.UPPER?")) == 1
    definitions = {1: cite(1, "device.CAPACITY is 16.")}
    lookup = {"id": 1, "question": "What are the documented values of device.CAPACITY?", "sources": [1]}
    assert exact_lookup(lookup, definitions).text == "device.CAPACITY is 16."
    table_lookup = {"id": 1, "question": "What is the 2025 median income in Table A-1?", "sources": [1]}
    assert exact_lookup(table_lookup, {1: cite(1, "Median income was $38,000 in 2025 (Table A-1).")}) is None
    assert aligned_table("| Group | 2025 (hours) | 2026 (hours) |\n|---|---|---|\n| Staff | 20 | 24 |") == {
        "columns": ["Group", "2025 (hours)", "2026 (hours)"], "rows": [["Staff", "20", "24"]]}
    assert aligned_table("Group Hours\nStaff 20 24") is None
    independent = "A contractor is eligible only after completing training."
    evidence = {1: cite(1, "Employees are eligible."), 2: cite(2, independent)}
    prompts = [{"id": 1, "question": "When is a contractor eligible?", "sources": [1, 2]},
               {"id": 2, "question": "What makes a contractor eligible?", "sources": [1, 2]}]
    draft = FocusedDraft(facts=[Fact(ask=i, source=1, text=independent) for i in (1, 2)])
    facts = validate_facts(draft, prompts, evidence, require_topic=False)
    assert [(row.ask, row.source) for row in facts] == [(1, 2), (2, 2)]

    def verify(schema, prompt, data):
        assert data["claims"][0]["ask"] == prompts[0]["question"]
        return Verdicts(verdicts=[Verdict(claim=1, status="supported", citation_id=2),
                                  Verdict(claim=2, status="unsupported", citation_id=2)])

    records, unavailable = verify_claims(
        [ClaimInput(text=row.text, citation_ids=[row.source]) for row in facts], list(evidence.values()),
        verify, scopes={item["id"]: (item["id"], item["question"]) for item in prompts})
    assert not unavailable
    assert [row["status"] for row in records] == ["supported", "unsupported"]
    final = focused_finalize({"focused_records": records, "focused_evidence": evidence,
                              "focused_unverified": [], "focused_facts": facts, "focused_prompts": prompts,
                              "verification_unavailable": False})["final"]
    assert final["status"] == "partial" and final["unresolved"] == [prompts[1]["question"]]
    assert [row["id"] for row in final["citations"]] == [2]
    print("Phase 5.2.3 checks passed: compound asks, table shape, conditional scope, citation repair and partial answers.")


if __name__ == "__main__":
    main()
