import json
import re

from app.text import content_tokens, sentences

_JSON_OBJECT = re.compile(r"\{.*\}", re.S)
_CITE = re.compile(r"\[\d+\]")


def correctness(answer: str, facts: list[str]) -> float:
    """Fraction of expected facts present in the answer, case-insensitive."""

    if not facts:
        return 1.0
    lowered = answer.lower()
    found = sum(1 for fact in facts if fact.lower() in lowered)
    return found / len(facts)


def faithfulness(answer: str, passages: list[str]) -> float:
    """Fraction of answer sentences supported by retrieved passages.

    A sentence counts as supported when at least half of its content words
    appear in the passages. With no passages (a direct answer) the heuristic
    does not invent a contradiction and returns 1.
    """

    cleaned = _CITE.sub("", answer)
    parts = [part for part in sentences(cleaned) if content_tokens(part)]
    if not parts:
        return 1.0
    if not passages:
        return 1.0
    source = content_tokens(" ".join(passages))
    supported = 0
    for sentence in parts:
        words = content_tokens(sentence)
        if words and len(words & source) / len(words) >= 0.5:
            supported += 1
    return supported / len(parts)


def retrieval_hit(
    *,
    expects_retrieval: bool,
    expected_documents: list[str],
    retrieved_documents: list[str],
    used_tool: bool,
) -> bool:
    """Whether the agent retrieved (or correctly skipped) the expected source."""

    if not expects_retrieval:
        return not used_tool
    if not used_tool:
        return False
    if not expected_documents:
        return True
    return any(name in expected_documents for name in retrieved_documents)


def parse_judge(text: str) -> tuple[float, float, str] | None:
    match = _JSON_OBJECT.search(text)
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
        faithfulness_score = float(payload["faithfulness"])
        correctness_score = float(payload["correctness"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    notes = str(payload.get("notes", ""))
    return (
        _clamp(faithfulness_score),
        _clamp(correctness_score),
        notes,
    )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
