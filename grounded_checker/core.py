"""Model independent claim checking and passage selection."""
from dataclasses import dataclass
import re
from typing import Protocol


@dataclass
class Result:
    claim: str
    verdict: str
    evidence: str | None


class Backend(Protocol):
    def similarities(self, claim: str, passages: list[str]) -> list[float]: ...

    def infer(self, premise: str, hypothesis: str) -> str: ...


def sentences(text: str) -> list[str]:
    """Split on sentence endings or newlines. Abbreviations may split incorrectly."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text.strip())
            if part.strip()]


_VERBS = r"can|may|must|will|are|is|have|has|receive|receives|go|goes|arrive|arrives|pay|pays|take|takes|cost|costs"
_SUBJECT = re.compile(rf"^(.+?)\s+({_VERBS})\b", re.IGNORECASE)
_CLAUSE = re.compile(rf"^(.+?)\s+(?:{_VERBS})\b", re.IGNORECASE)
_PREDICATE = re.compile(rf"^(?:{_VERBS})\b", re.IGNORECASE)


def extract_claims(text: str) -> list[str]:
    """Split clear coordinated clauses, preserving shared subjects.

    This deliberately handles a small set of common policy verbs. It leaves
    ambiguous clauses intact and does not split lists of objects.
    """
    claims = []
    for sentence in sentences(text):
        parts = re.split(r"\s+(?:and|but)\s+", sentence, flags=re.IGNORECASE)
        current = parts[0]
        extracted = []
        for part in parts[1:]:
            if re.search(r"\b(?:not|never|no|only|if|unless|except)\b|n't\b", current, re.IGNORECASE):
                extracted = []
                current = sentence
                break
            subject = _SUBJECT.match(current)
            if subject and _PREDICATE.match(part):
                extracted.append(current.rstrip(" ,.!?") + ".")
                modals = {"can", "may", "must", "will"}
                auxiliaries = modals | {"are", "is", "have", "has"}
                auxiliary = ""
                if subject.group(2).lower() in modals and part.split()[0].lower() not in auxiliaries:
                    auxiliary = subject.group(2)
                current = " ".join(word for word in (subject.group(1), auxiliary, part) if word)
            elif subject and _CLAUSE.match(part):
                extracted.append(current.rstrip(" ,.!?") + ".")
                current = part[0].upper() + part[1:]
            else:
                extracted = []
                current = sentence
                break
        claims.extend(extracted)
        claims.append(current)
    return claims


def check(reference: str, answer: str, backend: Backend, top_k: int = 1) -> list[Result]:
    """Check sentence-sized claims using retrieved passages and NLI."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    policy = sentences(reference)
    results = []
    for claim in extract_claims(answer):
        if claim in policy:
            results.append(Result(claim, "supported", claim))
            continue
        if not policy:
            results.append(Result(claim, "unsupported", None))
            continue
        scores = backend.similarities(claim, policy)
        if len(scores) != len(policy):
            raise ValueError("Expected one similarity score per policy sentence")
        indices = sorted(range(len(policy)), key=lambda i: (-scores[i], i))[:top_k]
        judgments = [(backend.infer(policy[i], claim), policy[i]) for i in indices]
        if any(label not in {"entailment", "contradiction", "neutral"} for label, _ in judgments):
            raise ValueError("Unknown NLI label")
        positive = next((w for label, w in judgments if label == "entailment"), None)
        negative = next((w for label, w in judgments if label == "contradiction"), None)
        if positive and negative:
            results.append(Result(claim, "needs_review", None))
        elif positive:
            results.append(Result(claim, "supported", positive))
        elif negative:
            results.append(Result(claim, "contradicted", negative))
        else:
            results.append(Result(claim, "unsupported", None))
    return results
