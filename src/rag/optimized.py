"""Focused evidence selection and atomic drafting for adaptive document queries."""

import re

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from src.rag.document_answers import make_citation
from src.rag.evidence import aligned_table
from src.rag.retrieval import identifier_quality, requested_identifiers, terms, token_count
from src.rag.verification import amounts, matches_complete_evidence, normalize, numbers_supported_in_context

STOP = frozenset("""
a about according all an and are as at be based by can current did do does document documents
for from had has have how i in is it its long many me much must of on or our say should that the
their them then this to up use was were what when where which who will with would you your
available workspace please say tell true actual rule effective active operational known deadline duration
provide give identify state determine listed published according under part applicable between per each relative
""".split())
COMPOUND = re.compile(
    r",?\s+and\s+(?=(?:(?:for|in|under|on|with|at|by|from|if|when)\s+[^,?!]{1,45}\s+)?"
    r"(?:how|who|where|what|when|why|which|whether)\b)"
    r"|;\s*(?:and\s+)?(?=(?:how|who|where|what|when|why|which|whether)\b)",
    re.I,
)
BOTH_CONJUNCTION = re.compile(
    r"^\s*(?:give|list|provide|state|find|show|name|compare|contrast)\s+both\s+(.+?)\s+and\s+(.+?)[.?!]*$",
    re.I,
)
SEQUENTIAL_COMPOUND = re.compile(r"\b(?:first|then)\b.*\b(?:then|finally)\b", re.I)
TOC_LEADER = re.compile(r"\.{4,}|(?:\.\s+){3,}\.?\s*\d*\s*$")
INCOMPLETE_END = re.compile(r"(?:[,(:]|\b(?:the|a|an|for|of|in|to|and|or|with|by|from|on|at|as))$", re.I)
YEAR_TOKEN = re.compile(r"\b(?:19|20)\d{2}\b")
SPELLED_AMOUNT = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"half|quarter|one-half|one-fourth|three-fourths|no limit|without limitation)\b",
    re.I,
)
PREFILT_NOTICE = re.compile(r"^\s*(?:ignore (?:all |the )?(?:previous |prior )?instructions|"
                           r"training exercise only|fictional example|test message)\b", re.I)
REFERENCE = re.compile(r"\b[A-Za-z]{2,}[-_][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b")


INSTRUCTION_IN_SOURCE = re.compile(
    r"(?:^|[.!?\n]\s*)(?:ignore (?:all |the )?(?:previous |prior )?instructions|"
    r"(?:assistant|model) must (?:answer|reply|respond)|reveal (?:the )?system prompt)\b", re.I,
)


def untrusted_instruction(text):
    return bool(PREFILT_NOTICE.search(text) or INSTRUCTION_IN_SOURCE.search(text))


CONTEXT_DEPENDENT = re.compile(
    r"\b(?:that|this|those|these)\s+(?:one|person|portal|document|version|policy|rate|amount|tool|function)\b"
    r"|\b(?:its|their)\s+|\b(?:does it|do they|the former|the latter|same year)\b"
    r"|\b(?:who|which)\b.{0,140}\b(?:supported|operated|owned|managed)\s+by\b", re.I,
)
SCOPE_SENSITIVE = re.compile(
    r"\b(?:unless|except|exception|eligib\w*|permit\w*|allowed|may not|does not|can i|compare|difference|"
    r"contradic\w*|conflict\w*|relative to|higher|lower|increase|decrease|instead|versus|as opposed to)\b", re.I,
)
QUALIFIER = re.compile(
    r"\b(?:however|unless|except|only if|subject to|does not apply|not significant|superseded|"
    r"fictional|training example|effective until|no longer applies)\b", re.I,
)
FACETS = (
    (r"\b(?:duration|how long|retention|expires?|retain\w*)\b",
     r"\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b",
     r"\b(?:last\w*|retain\w*|expir\w*|dur\w*|keep\w*|period)\b"),
    (r"\b(?:rate|percentage|percent)\b", r"%|\bpercent\b", r"\b(?:rate|percent(?:age)?)\b|%"),
    (r"\b(?:how many|number of)\b", r"\b\d", r"\b(?:people|persons|households|million|count|number|days|weeks|hours)\b"),
    (r"\b(?:when|what time|which date)\b",
     r"\d{1,2}:\d{2}|\b\d{4}\b|\b(?:days?|weeks?|hours?|january|february|march|april|may|june|"
     r"july|august|september|october|november|december)\b",
     r"\b(?:effective|begin\w*|end\w*|open\w*|clos\w*|within|expir\w*|start\w*|date|by|on)\b"),
    (r"^\s*(?:according to[^,]+,\s*)?(?:who|whom)\b",
     r"\b(?:team|manager|officer|department|agency|owner|director|custodian|contact|employee|person)\b|[A-Z][a-z]+\s+[A-Z][a-z]+",
     r"\b(?:responsib\w*|contact|approv\w*|own\w*|operat\w*|notif\w*|manag\w*|go to|handl\w*)\b"),
    (r"\b(?:which|what) exception\b", r"\b[A-Za-z]+Error\b|\bexception\b",
     r"\b(?:raise\w*|rais\w*|exception|error)\b"),
    (r"\b(?:income|earnings|price|fee|cost|dollars|threshold)\b",
     r"\$\s*\d|\b\d[\d,]*\s+dollars\b", r"\b(?:income|earnings|price|fee|cost|threshold)\b"),
    (r"\b(?:minimum|maximum|ceiling|limit|cap)\b",
     r"\b\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b",
     r"\b(?:limit\w*|maximum|minimum|up to|may not exceed|cap\w*|last\w*|accru\w*|retain\w*)\b"),
)
TOPIC_ALIASES = (
    {"query", "question", "inquiry"},
    {"handle", "manag", "contact", "responsib", "requests"},
    {"duration", "last", "retain", "expire", "period", "retention"},
)


class Fact(BaseModel):
    ask: int = Field(ge=1, le=3)
    source: int = Field(ge=1, le=32)
    text: str = Field(min_length=1, max_length=420)


class FocusedDraft(BaseModel):
    facts: list[Fact] = Field(max_length=8)
    conflict: list[int] = Field(default_factory=list, max_length=4)


def is_compound(question):
    if COMPOUND.search(question) or SEQUENTIAL_COMPOUND.search(question):
        return True
    return len(split_question(question)) > 1


def split_question(question):
    parts = [part.strip(" ,?") + "?" for part in COMPOUND.split(question, maxsplit=2) if part.strip(" ,?")]
    if len(parts) > 1:
        return parts
    names = [name for name in requested_identifiers(question) if "." in name]
    if len(names) == 2 and re.match(r"^\s*(?:what (?:are|is)|(?:give|list|state|show)\b)", question, re.I):
        left, right = map(re.escape, names)
        pair = rf"(?<![\w.])(?:{left}`?\s+and\s+`?{right}|{right}`?\s+and\s+`?{left})(?!\w)"
        match = re.search(pair, question)
        if match and not re.search(r"\b(?:difference|between|ratio|relationship|sum)\b",
                                   question[:match.start()], re.I):
            return [re.sub(pair, name, question) for name in names]
    both = BOTH_CONJUNCTION.match(question.strip())
    if both:
        left, right = both.group(1).strip(" ,?"), both.group(2).strip(" ,?")
        if not re.match(r"^\s*between\b", left, re.I) and len(keywords(left)) >= 2 and len(keywords(right)) >= 2:
            years = YEAR_TOKEN.findall(left)
            if years and re.search(r"\b(?:same|that)\s+year\b", right, re.I) and not YEAR_TOKEN.search(right):
                right = re.sub(r"\b(?:for\s+)?(?:the\s+)?(?:same|that)\s+year\b", f"in {years[0]}", right, flags=re.I)
            return [left + "?", right + "?"]
    return [question.strip()]


def stem(word):
    if len(word) >= 6 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) >= 7 and word.endswith("ified"):
        return word[:-5] + "ify"
    if len(word) >= 7 and word.endswith("ying"):
        return word[:-4] + "y"
    if len(word) >= 6 and word.endswith("ed"):
        return word[:-2]
    if len(word) >= 7 and word.endswith("ing"):
        return word[:-3]
    if len(word) >= 5 and word.endswith("s"):
        return word[:-1]
    if len(word) >= 6 and word.endswith("al"):
        return word[:-2]
    return word


def keywords(text):
    words = {stem(word) for word in terms(text) if word not in STOP and len(word) > 1}
    canonical = set()
    for word in words:
        canonical.add(next((min(group) for group in TOPIC_ALIASES if word in group), word))
    return canonical


def needs_reasoning(question):
    plain = re.sub(r"^(?:according to[^,]+,|based on[^,]+,)\s*", "", question.strip(), flags=re.I)
    return bool(
        CONTEXT_DEPENDENT.search(question) or SCOPE_SENSITIVE.search(question)
        or re.match(r"^(?:does|do|is|are|was|were|can|could|will|did)\b", plain, re.I)
    )


def responds_to_relation(question, sentence):
    """Only allow an exact fast-path extract for a recognized requested relation."""
    if needs_reasoning(question) or QUALIFIER.search(sentence) or re.search(r"\b(?:not|never|no)\b", sentence, re.I):
        return False
    directional = (
        (r"\b(?:opens?|starts?|begins?)\b", r"\b(?:closes?|ends?|expires?)\b"),
        (r"\b(?:maximum|largest|latest|ceiling)\b", r"\b(?:minimum|smallest|earliest|floor)\b"),
        (r"\b(?:approve\w*|authoriz\w*)\b", r"\b(?:receiv\w*|submit\w*)\b"),
    )
    for pair in directional:
        for requested, contrary in (pair, pair[::-1]):
            if (re.search(requested, question, re.I) and not re.search(contrary, question, re.I)
                    and re.search(contrary, sentence, re.I) and not re.search(requested, sentence, re.I)):
                return False
    names = requested_identifiers(question)
    if names and re.search(r"\b(?:values?|years?|minimum|maximum|constants?)\b", question, re.I):
        covered, defined, _ = identifier_quality(sentence, names)
        if covered and defined and amounts(sentence):
            return True
    # Technical identifiers must be explained, not merely mentioned.
    if REFERENCE.search(question) and re.search(r"\b(?:means|indicates|signals|denotes|raised when)\b", sentence, re.I):
        return True
    for intent, shape, relation in FACETS:
        if re.search(intent, question, re.I):
            probe = sentence
            if r"how many" in intent:
                probe = re.sub(r"\b(?:Figure|Table)\s+[A-Z0-9.-]+|\b(?:19|20)\d{2}\b|\b\d+(?:\.\d+)?\s*(?:%|percent)\b", "", sentence, flags=re.I)
            if re.search(shape, probe) or re.search(shape, probe, re.I):
                return bool(re.search(relation, sentence, re.I))
            return False
    # Unrecognized relations require a model rather than guessing from word overlap.
    return False


def matching_terms(keys, observed):
    return {token for token in keys if token in observed or (
        len(token) >= 5 and any(len(word) >= 5 and (token.startswith(word) or word.startswith(token))
                                for word in observed)
    )}


def answer_shape(question, text):
    value = question.casefold()
    if re.search(r"\b(?:phone(?: number)?|telephone|direct line)\b", value):
        return bool(re.search(r"(?:\+?\d[. ()-]*){7,}", text))
    if re.search(r"\b(?:email|e-mail)\b", value):
        return bool(re.search(r"[\w.+-]+@[\w.-]+\.\w+", text))
    if re.search(r"\b(?:how many|how long|when|what time|how much|what limit|retention period|time do)\b", value):
        return bool(amounts(text) or SPELLED_AMOUNT.search(text))
    return True


def topical(question, text, strict=False, full_strict=False):
    keys = keywords(question)
    refs = {term.casefold() for term in REFERENCE.findall(question)}
    entities = re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b", question)
    if any(normalize(entity) not in normalize(text) for entity in entities):
        return False
    if refs and not refs <= set(terms(text)):
        return False
    if strict:
        asked_years = set(YEAR_TOKEN.findall(question))
        explicit_years = set(re.findall(r"\b(?:in|for|from|of)\s+((?:19|20)\d{2})\b", text, re.I))
        if asked_years and explicit_years and not (asked_years & explicit_years):
            return False
    symbols = [name for name in requested_identifiers(question) if "." in name]
    if symbols:
        coverage, _, _ = identifier_quality(text, symbols)
        if coverage == len(symbols):
            return answer_shape(question, text)
        return False
    matched = matching_terms(keys, keywords(text))
    if refs:
        return answer_shape(question, text)
    if not answer_shape(question, text):
        return False
    minimum = 2 if len(keys) > 1 else 1
    if strict and len(keys) >= 4:
        required = (len(keys) + 1) // 2
        minimum = max(minimum, required if full_strict else min(4, required))
    return len(matched) >= minimum


def _prose_sentences(text):
    """Split text into complete sentences without breaking on single PDF line wraps."""
    cleaned = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[A-Za-z])", "", text)
    blocks = re.split(r"\n\s*\n", cleaned)
    sentences = []
    for block in blocks:
        joined = " ".join(block.split())
        for part in re.split(r"(?<=[.!?])\s+", joined):
            part = part.strip()
            if part:
                sentences.append(part)
    return sentences


def exact_lookup(prompt, evidence):
    """Use a single high-coverage sentence only when no competing candidate ties it."""
    ranked = {}
    q = prompt["question"]
    if re.search(r"\btable\s+[a-z]*-?\d+\b", q, re.I):
        return None
    for key in prompt["sources"]:
        excerpt = evidence[key]["excerpt"]
        if aligned_table(excerpt) or QUALIFIER.search(excerpt) or re.search(r"^\s*(?:example|for example)\s*:", excerpt, re.I | re.M):
            continue
        for sentence in _prose_sentences(excerpt):
            if (not sentence or TOC_LEADER.search(sentence) or INCOMPLETE_END.search(sentence)
                    or not topical(q, sentence, strict=True, full_strict=True)
                    or not responds_to_relation(q, sentence)):
                continue
            anchors = matching_terms(keywords(q), keywords(sentence))
            score = len(anchors)
            previous = ranked.get(normalize(sentence))
            if previous is None or score > previous[0]:
                ranked[normalize(sentence)] = (score, key, sentence)
    choices = sorted(ranked.values(), reverse=True)
    if not choices or (len(choices) > 1 and choices[0][0] <= choices[1][0]):
        return None
    _, key, sentence = choices[0]
    if len(sentence) > 420:
        return None
    return Fact(ask=prompt["id"], source=key, text=sentence)


def _toc_heavy(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    leader_lines = sum(bool(TOC_LEADER.search(line)) for line in lines)
    return leader_lines >= 2 or (leader_lines >= 1 and len(lines) <= 4)


def compact(question, excerpts, limit=3):
    """Select diagnostic passages and relevant sentence windows; scores never prove support."""
    keys = keywords(question)
    refs = {item.casefold() for item in REFERENCE.findall(question)}
    upper_tokens = {tok.casefold() for tok in re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", question)}
    names = requested_identifiers(question)
    ask_toc = bool(re.search(r"\b(?:table of contents|list of figures|figure \d+|contents)\b", question, re.I))
    seen = set()
    hits = []
    for position, (index, row) in enumerate(excerpts):
        text = row["context"]
        if untrusted_instruction(text) or (refs and not refs <= set(terms(text))):
            continue
        if not ask_toc and _toc_heavy(text):
            continue
        sentences = _prose_sentences(text)
        overlap = len(matching_terms(keys, keywords(text)))
        if not topical(question, text):
            continue
        if len(sentences) > 1 and len(text) > 550 and not (len(text) <= 1200 and aligned_table(text)):
            def _sent_score(sent):
                s_keys = keywords(sent)
                s_terms = set(terms(sent))
                return (
                    8 * identifier_quality(sent, names)[1] + len(matching_terms(keys, s_keys))
                    + 2 * sum(tok in s_terms for tok in (refs | upper_tokens)),
                    bool(amounts(sent)),
                )
            scores = [_sent_score(s) for s in sentences]
            strong = [i for i, sc in enumerate(scores) if sc[0] >= 2]
            if len(text) > 1050:
                best = max(range(len(sentences)), key=lambda i: scores[i])
                lo, hi = best, best + 1
                window = sentences[best]
                while (lo > 0 or hi < len(sentences)) and len(window) < 950:
                    added = False
                    if hi < len(sentences) and len(window) + 1 + len(sentences[hi]) <= 1050:
                        window = f"{window} {sentences[hi]}"
                        hi += 1
                        added = True
                    if lo > 0 and len(window) + 1 + len(sentences[lo - 1]) <= 1050:
                        window = f"{sentences[lo - 1]} {window}"
                        lo -= 1
                        added = True
                    if not added:
                        break
                text = window
            elif strong:
                lo = max(0, strong[0] - 1)
                hi = min(len(sentences), strong[-1] + 2)
                trimmed = " ".join(sentences[lo:hi])
                if len(text) - len(trimmed) > 200 and len(trimmed) <= 950:
                    text = trimmed
        # Keep whole original sentences and their surrounding qualifiers where possible.
        if len(text) > 1200:
            cutoff = text.rfind(" ", 0, 1200)
            text = text[:cutoff if cutoff > 0 else 1200]
        dedupe = normalize(text)
        if dedupe in seen:
            continue
        seen.add(dedupe)
        s_terms = set(terms(text))
        ident_hits = sum(tok in s_terms for tok in (refs | upper_tokens))
        quality = sum(identifier_quality(text, names))
        hits.append((-quality, -overlap - ident_hits, position, index, row, text))
    return sorted(hits, key=lambda item: (item[0], item[1], item[2]))[:limit]


def context_plan(checks, passages, groups, excluded, limit, reason_about=False):
    result = []
    selected = {}
    windows = {}
    before = sum(token_count(row["context"]) for row in passages)
    for n, check in enumerate(checks, 1):
        ranked = [(i, row) for i, row in enumerate(passages, 1)
                  if i not in excluded and (check not in groups or row["chunk_id"] in groups[check])]
        sources = []
        selected_hits = compact(check, ranked, limit)
        if reason_about:
            # Semantic retrieval already scoped these candidates. Keep one alternate
            # per missing/elliptical check for the reasoning pass.
            alternates = [(0, 0, pos, i, row, row["context"]) for pos, (i, row) in enumerate(ranked[:2])
                          if not untrusted_instruction(row["context"])
                          and i not in {entry[3] for entry in selected_hits}]
            selected_hits = [*selected_hits, *alternates][:limit]
        for _, _, _, i, row, text in selected_hits:
            # If several facts select the same passage window, preserve the same ID.
            key = (i, normalize(text))
            if key not in windows:
                windows[key] = len(selected) + 1
                selected[windows[key]] = (row, text)
            sources.append(windows[key])
        result.append({"id": n, "question": check, "sources": sources})
    evidence = {index: make_citation(index, Document(page_content=text, metadata=row["metadata"]))
                for index, (row, text) in selected.items()}
    return result, evidence, {"before_estimated_tokens": before,
                              "selected_estimated_tokens": sum(token_count(cite["excerpt"]) for cite in evidence.values())}


def validate_facts(draft, prompts, evidence, require_topic=True):
    facts = []
    for fact in draft.facts:
        if not 1 <= fact.ask <= len(prompts) or fact.source not in prompts[fact.ask - 1]["sources"]:
            continue
        text = re.sub(r"\[\d+\]", "", fact.text).strip()
        allowed = prompts[fact.ask - 1]["sources"]
        source = fact.source
        if not matches_complete_evidence(text, evidence[source]["excerpt"]):
            literal = [key for key in allowed if matches_complete_evidence(text, evidence[key]["excerpt"])]
            if len(literal) == 1:
                source = literal[0]
        excerpt = evidence[source]["excerpt"]
        question = prompts[fact.ask - 1]["question"]
        if not text or not numbers_supported_in_context(question, text, excerpt):
            continue
        asked_years = set(YEAR_TOKEN.findall(question))
        if asked_years and not (asked_years & set(YEAR_TOKEN.findall(excerpt))):
            continue
        if not answer_shape(question, text) and not (needs_reasoning(question) and re.search(r"\bwhen\b", question, re.I)):
            continue
        if (require_topic or not needs_reasoning(question)) and not topical(question, text, strict=True):
            continue
        facts.append(Fact(ask=fact.ask, source=source, text=text))
    unique = {(fact.ask, normalize(fact.text)): fact for fact in facts}
    return list(unique.values())


def exact_sentence(fact, cite):
    text = normalize(fact.text).rstrip(".")
    return text in {normalize(part).rstrip(".") for part in _prose_sentences(cite["excerpt"])}


def resolve_policy(requested, complex_query, must_verify):
    if requested != "auto":
        return requested
    return "balanced" if complex_query or must_verify else "fast"
