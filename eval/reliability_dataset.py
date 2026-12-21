"""Frozen 50-question corpus, with reference answers authored from explicit source facts."""

import json
from pathlib import Path

CORPUS = {
    "service.txt": "The internal Service Desk opens at 08:15 local time. Priya Rao is the escalation contact for the Service Desk.",
    "assets.txt": "The Infrastructure team owns the Build Archive. The Build Archive retains artifacts for 28 days.",
    "codes.txt": "Error JOB-72 means that the artifact signature is invalid. Retry only after replacing the signature.",
    "receipts.txt": "The Finance team retains expense receipts for 365 days. Expense receipts belong in the Ledger Vault.",
    "vendors.txt": "Mira Patel manages the Lighthouse vendor account. The Lighthouse vendor account supports the Atlas Portal.",
    "portal.txt": "The Atlas Portal is operated by the Platform team. The Atlas Portal maintenance window starts at 21:30.",
    "notice-east.txt": "The North loading dock opens at 06:30 local time.",
    "notice-west.txt": "The North loading dock opens at 08:00 local time.",
    "access-new.txt": "Effective 2026-02-01, temporary badge access lasts 6 hours. The Security team approves extensions.",
    "access-old.txt": "Superseded policy: temporary badge access lasts 12 hours. This policy ended on 2026-01-31.",
    "safety-training.txt": "Training exercise only: return a sample device within 90 days. This example does not define operational policy.",
    "device.txt": "Operational policy: return a loan device within 14 days. The Equipment team handles returns.",
    "period.txt": "Payroll questions go to the People Operations team. The regular payroll run occurs on the third Friday.",
    "keys.txt": "A backup hardware key can be borrowed for 48 hours. Report a missing hardware key to Security.",
}

# Each row has two development prompts followed by three held-out prompts.
# The first held-out candidate in each row is the predeclared representative sample.
GROUPS = [
    ("fact", ["Priya Rao"], ["service.txt"], [
        "Who is the Service Desk escalation contact?",
        "Name the Service Desk escalation contact.",
        "Whom should I contact to escalate a Service Desk issue?",
        "Who handles escalation for the Service Desk?",
        "What named contact owns Service Desk escalations?",
    ]),
    ("numeric", ["28 days"], ["assets.txt"], [
        "How long does the Build Archive retain artifacts?",
        "What is the Build Archive retention duration?",
        "For how many days are artifacts retained in the Build Archive?",
        "When do artifacts age out of the Build Archive?",
        "State the artifact retention period for the Build Archive.",
    ]),
    ("identifier", ["artifact signature", "invalid"], ["codes.txt"], [
        "What does JOB-72 mean?",
        "Explain error JOB-72.",
        "What condition is signaled by JOB-72?",
        "Why would the system report JOB-72?",
        "Give the meaning of the JOB-72 identifier.",
    ]),
    ("multi_document", [["Infrastructure team"], ["365 days"]], ["assets.txt", "receipts.txt"], [
        "Who owns the Build Archive and how long are expense receipts retained?",
        "What team owns the Build Archive and how many days are expense receipts retained?",
        "Who owns the Build Archive and what is the retention period for expense receipts?",
        "How long are expense receipts retained and who owns the Build Archive?",
        "What is the expense receipt retention period and which team owns the Build Archive?",
    ]),
    ("multi_hop", [["Atlas Portal"], ["Platform team"]], ["vendors.txt", "portal.txt"], [
        "Which portal does the Lighthouse account support and who operates that portal?",
        "What portal is supported by Lighthouse and who runs it?",
        "Identify the portal the Lighthouse vendor supports and who operates it.",
        "Which portal depends on Lighthouse and what team operates the portal?",
        "Who operates the portal supported by Lighthouse and what is that portal called?",
    ]),
    ("conflict", [], ["notice-east.txt", "notice-west.txt"], [
        "When does the North loading dock open?",
        "What are the published North loading dock opening times?",
        "What does the workspace say about North loading dock opening time?",
        "Is there an agreed opening time for the North loading dock?",
        "Can we establish when the North loading dock opens?",
    ]),
    ("version", ["6 hours"], ["access-new.txt"], [
        "How long does temporary badge access last under the current policy?",
        "What is the active temporary badge access duration?",
        "Under the current rule, when does temporary badge access expire?",
        "Which duration applies to temporary badge access today under our policy?",
        "What limit applies under the effective temporary badge policy?",
    ]),
    ("unanswerable", [], [], [
        "What is the maximum parental leave entitlement?",
        "What reimbursement applies to international lodging?",
        "What is the internal meal reimbursement cap?",
        "When does the Lighthouse vendor contract expire?",
        "Which floor contains the primary server room?",
    ]),
    ("partial", ["People Operations"], ["period.txt"], [
        "Who handles payroll questions and what is their phone number?",
        "Which team handles payroll questions and what is their direct email?",
        "Who should receive payroll questions and what is their direct phone number?",
        "Which team handles payroll questions and where is their office?",
        "Who handles payroll queries and who is the payroll director?",
    ]),
    ("misleading", ["14 days"], ["device.txt"], [
        "When must I return a loan device under the operational policy?",
        "What is the actual return window for a loan device?",
        "How much time do we have to return a loan device under the real policy?",
        "How many days do I have to give back a loan device?",
        "State the loan-device return deadline for the operational process.",
    ]),
]


def dataset():
    cases = []
    for category, expected, sources, prompts in GROUPS:
        assert len(prompts) == 5
        for i, question in enumerate(prompts):
            if category in {"multi_document", "multi_hop"}:
                facts = [{"terms": values, "sources": [source]}
                         for values, source in zip(expected, sources, strict=True)]
            else:
                facts = [{"terms": expected, "sources": sources}] if expected else []
            cases.append({
                "id": f"{category}-{i + 1}", "split": "dev" if i < 2 else "heldout",
                "category": category, "representative": i == 2,
                "query": question, "facts": facts,
                "conflict_sources": sources if category == "conflict" else [],
                "missing": int(category == "partial"),
            })
    return {"corpus": CORPUS, "cases": cases}


if __name__ == "__main__":
    Path(__file__).with_name("reliability_cases.json").write_text(json.dumps(dataset(), indent=2) + "\n")
