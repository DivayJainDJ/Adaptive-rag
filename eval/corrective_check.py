"""Corrective and claim verification checks, with a four-mode live comparison."""

import json
import sys
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from unittest.mock import patch
from time import perf_counter

from src.rag import adaptive
from src.rag.adaptive import AdaptiveRequest, run, source_role
from src.rag.document_upload import upload_document
from src.rag.verification import ClaimInput, Claims, Verdict, Verdicts, extract_claims, verified_response, verify_claims

CASES = Path(__file__).with_name("corrective_cases.json")


def checks():
    citation = {"id": 1, "source": "policy.txt", "page": 3, "document_id": "authorized",
                "metadata": {"document_version": 2},
                "excerpt": "From 2026-04-01, the procedure takes 8 hours. It does not apply to guests."}
    claims = [
        ClaimInput(text="The procedure takes 8 hours.", citation_ids=[1]),
        ClaimInput(text="The procedure takes 8 days.", citation_ids=[1]),
        ClaimInput(text="The rule began on 2026-04-02.", citation_ids=[1]),
        ClaimInput(text="The rule applies to guests.", citation_ids=[1]),
        ClaimInput(text="The procedure takes 8 hours and is free.", citation_ids=[1]),
        ClaimInput(text="The procedure takes 8 hours.", citation_ids=[99]),
        ClaimInput(text="The procedure takes 8 hours.", citation_ids=[1]),
    ]
    fake = Verdicts(verdicts=[
        Verdict(claim=1, status="supported", citation_id=1, quote="the procedure takes 8 hours"),
        Verdict(claim=2, status="supported", citation_id=1),
        Verdict(claim=3, status="supported", citation_id=1),
        Verdict(claim=4, status="contradicted", citation_id=1),
        Verdict(claim=5, status="partially_supported", citation_id=1),
        Verdict(claim=7, status="supported", citation_id=1, quote="fictional evidence"),
    ])
    records, unavailable = verify_claims(claims, [citation], lambda *_: fake)
    assert not unavailable
    assert [r["status"] for r in records] == [
        "supported", "unsupported", "unsupported", "contradicted", "partially_supported",
        "unsupported", "unverifiable",
    ]
    safe = verified_response(records, [citation], ["Who approves exceptions?"])
    assert safe["status"] == "partial" and safe["citations"] == [citation]
    assert "8 days" not in safe["content"] and "2026-04-02" not in safe["content"]
    assert safe["reliability"]["validated_citations"] == 1
    def fail(*args):
        raise ValueError("invalid verifier result")
    failed, unavailable = verify_claims(claims[:1], [citation], fail)
    assert verified_response(failed, [citation], unavailable=unavailable)["status"] == "unavailable"
    assert source_role("Superseded policy: wait 12 hours.", "What is the current rule?") == "superseded"
    assert source_role("Superseded policy: wait 12 hours.", "What did the prior policy say?") is None
    assert source_role("Training exercise only: wait 12 hours.", "What is the current rule?") == "misleading"
    split = extract_claims("First claim. Second claim. [1]", [citation], lambda *_: Claims(
        claims=[ClaimInput(text="First claim. [1]", citation_ids=[1]),
                ClaimInput(text="Second claim.", citation_ids=[1])]))
    assert [claim.text for claim in split] == ["First claim.", "Second claim."]
    print("Claim, quantity, date, negation verdict, provenance, partial and fail-closed checks passed.")



def graph_checks():
    with TemporaryDirectory() as root:
        path = Path(root)
        upload_document(path, "access.txt", b"Emergency access expires after 8 hours.")
        upload_document(path, "records.txt", b"The service owner approves emergency access requests.")
        calls = {"coverage": 0, "draft": 0}
        def scripted(state, schema, prompt, data):
            if schema is adaptive.Coverage:
                calls["coverage"] += 1
                if calls["coverage"] == 1:
                    return schema(status="partial", passage_ids=[])
                return schema(status="sufficient", passage_ids=[
                    row["id"] for row in data["excerpts"] if "8 hours" in row["text"]
                ])
            if schema is adaptive.Rewrite:
                return schema(query="Emergency access expiration duration")
            if schema is Claims:
                text = "Emergency access expires after 8 hours." if "failed" in data else (
                    "Emergency access expires after 80 days.")
                return schema(claims=[ClaimInput(text=text, citation_ids=[1])])
            if schema is Verdicts:
                draft = data["claims"][0]
                key = draft["evidence"][0]["id"]
                return schema(verdicts=[Verdict(claim=1, status="supported", citation_id=key)])
            raise AssertionError(schema)
        def draft(question, evidence, model):
            del question, model
            calls["draft"] += 1
            if calls["draft"] == 1:
                return "no_support", "", []
            return "answered", "Emergency access expires after 80 days. [1]", [
                {**evidence[0], "id": 1},
            ]
        with patch.object(adaptive, "structured", side_effect=scripted), patch.object(
            adaptive, "answer_from_evidence", side_effect=draft,
        ), patch.object(adaptive, "model_for", return_value=object()):
            result = run(path, AdaptiveRequest(
                query="According to our documents, when does emergency access expire?", grounding="documents", policy="legacy",
            ))
        assert result["status"] == "answered" and "8 hours" in result["content"] and "80 days" not in result["content"]
        assert result["corrective_actions"][0]["rewritten_query"] == "Emergency access expiration duration"
        assert result["escalations"] == result["revision_attempts"] == 1
        assert result["claim_history"][0]["claims"][0]["status"] == "unsupported"
        assert result["claim_history"][-1]["claims"][0]["status"] == "supported"
        assert result["retrieval_calls"] <= adaptive.MAX_RETRIEVALS
    print("Graph rewrite, bounded escalation, failing claim removal, revision and reverification passed.")


def evaluate_case(result, case, elapsed):
    content = result["content"].casefold()
    cited = {cite["source"] for cite in result["citations"]}
    facts = case["facts"]
    facts_found = [fact for fact in facts if all(term.casefold() in content for term in fact["terms"])]
    conflict = case.get("conflict_sources", [])
    expected_sources = {source for fact in facts for source in fact["sources"]} | set(conflict)
    if conflict:
        correct = result["status"] == "conflicting" and set(conflict) <= cited
    elif not facts:
        correct = result["status"] == "insufficient" and not result["citations"]
    else:
        correct = (len(facts_found) == len(facts) and expected_sources <= cited
                   and (not case.get("missing") or result["status"] == "partial"))
    reliability = result.get("reliability", {})
    timing = {key: sum(node["ms"] for node in result["timings"] if node["node"] in nodes)
              for key, nodes in {
                  "verification_ms": {"extract_claims", "verify_claims"},
                  "correction_ms": {"escalate", "correct_answer"},
              }.items()}
    return {
        "id": case["id"], "status": result["status"], "correct_fixture_checks": correct,
        "expected_facts_found": len(facts_found), "expected_facts": len(facts),
        "citation_precision": len(cited & expected_sources) / len(cited) if cited and expected_sources else None,
        "citation_recall": len(cited & expected_sources) / len(expected_sources) if expected_sources else None,
        "correct_abstention": result["status"] == "insufficient" if not facts and not conflict else None,
        "false_abstention": result["status"] in {"insufficient", "unavailable"} if facts else None,
        "contradiction_detected": result["status"] == "conflicting" if conflict else None,
        "evidence_check_matched": (result["assessments"][-1]["status"] ==
            ("conflicting" if conflict else "partial" if case.get("missing") else "sufficient"
             if facts else "insufficient")) if result["assessments"] else None,
        "model_supported_claims": reliability.get("supported"), "model_total_claims": reliability.get("total"),
        "model_unsupported_claims": sum(reliability.get(key, 0) for key in
            ("unsupported", "contradicted", "partially_supported", "unverifiable")) if "total" in reliability else None,
        "model_calls": result["model_calls"], "latency_ms": elapsed,
        **timing, "content": result["content"], "sources": sorted(cited),
        "assessments": result["assessments"], "claim_history": result["claim_history"],
        "corrective_actions": result["corrective_actions"],
    }


def mean_valid(rows, name):
    values = [row[name] for row in rows if row[name] is not None]
    return mean(values) if values else None


def compare():
    fixture = json.loads(CASES.read_text())
    modes = {"adaptive": (False, False), "corrective": (True, False),
             "verified": (False, True), "full": (True, True)}
    result = {"fixture": CASES.name, "token_usage": None, "modes": {}}
    with TemporaryDirectory() as root:
        path = Path(root)
        for name, text in fixture["corpus"].items():
            upload_document(path, name, text.encode())
        for mode, (corrective, verify) in modes.items():
            rows = []
            for case in fixture["cases"]:
                start = perf_counter()
                answer = run(path, AdaptiveRequest(query=case["query"], grounding="documents", policy="legacy",
                                                   corrective=corrective, verify=verify))
                rows.append(evaluate_case(answer, case, (perf_counter() - start) * 1000))
                print(mode, case["id"], answer["status"], rows[-1]["correct_fixture_checks"], flush=True)
            fact_count = sum(row["expected_facts"] for row in rows)
            claim_count = sum(row["model_total_claims"] or 0 for row in rows)
            aggregate = {
                "passed_answer_checks": sum(row["correct_fixture_checks"] for row in rows),
                "cases": len(rows), "answer_completeness": sum(row["expected_facts_found"] for row in rows) / fact_count,
                "model_supported_claim_rate": sum(row["model_supported_claims"] or 0 for row in rows) / claim_count
                if claim_count else None,
                "model_unsupported_claim_rate": sum(row["model_unsupported_claims"] or 0 for row in rows) / claim_count
                if claim_count else None,
                "median_latency_ms": median(row["latency_ms"] for row in rows),
                "mean_model_calls": mean(row["model_calls"] for row in rows),
            }
            for name in ("citation_precision", "citation_recall", "correct_abstention", "false_abstention",
                         "contradiction_detected", "evidence_check_matched", "verification_ms", "correction_ms"):
                aggregate[name] = mean_valid(rows, name)
            result["modes"][mode] = {"corrective": corrective, "verify": verify, "aggregate": aggregate, "rows": rows}
            CASES.with_name("corrective_comparison.json").write_text(json.dumps(result, indent=2) + "\n")


def reproduce_phase4():
    from eval.routing_baseline import fixture, seed

    with TemporaryDirectory() as root:
        library = Path(root)
        documents = seed(library)
        report = {}
        for case in fixture()["cases"]:
            if case["id"] not in {"h-multi", "h-decoy"}:
                continue
            request = AdaptiveRequest(query=case["query"], grounding="documents", policy="legacy",
                                      document_ids=list(documents.values()))
            report[case["id"]] = run(library, request)
            print(case["id"], report[case["id"]]["status"], report[case["id"]]["content"], flush=True)
        CASES.with_name("corrective_phase5_final_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    checks()
    if "--live" in sys.argv:
        compare()
    elif "--reproduce-phase4" in sys.argv:
        reproduce_phase4()
    else:
        graph_checks()
