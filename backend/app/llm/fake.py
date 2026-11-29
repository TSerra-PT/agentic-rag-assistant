import hashlib
import math
import re

from app.llm.types import ChatMessage, Completion, ToolCall, ToolSpec
from app.text import content_tokens, sentences

_PASSAGE = re.compile(r"\[(\d+)\] \(([^)]*)\)\n(.*?)(?=\n\n\[\d+\] \(|\Z)", re.S)
_SMALLTALK = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|what can you do|who are you|help)(\b|[!?.]|$)",
    re.IGNORECASE,
)

DIRECT_REPLY = (
    "I answer questions about the documents in your library. "
    "Ask about an API, an incident, or the indexing guidelines, "
    "and I will retrieve the relevant passages before I answer."
)


class FakeEmbeddings:
    """Deterministic lexical embeddings.

    Each token is hashed into a fixed bucket with a sign, then the vector is
    L2-normalized. Overlapping wording ranks together, which is enough for the
    demo, the tests, and CI to retrieve without an API key. It is not a
    semantic model; set EMBEDDING_PROVIDER to replace it.
    """

    def __init__(self, dimensions: int) -> None:
        self.dimensions = dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [_embed_one(text, self.dimensions) for text in texts]

    async def aclose(self) -> None:
        return None


class FakeChatModel:
    """A tool-calling stand-in with no network access.

    The first turn on a document question calls ``search_documents``. If that
    result shares almost no wording with the question, it searches once more.
    The final turn quotes the retrieved sentences that overlap the question
    and keeps their citation numbers. Greetings are answered directly.
    """

    async def complete(
        self,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
    ) -> Completion:
        user = _last_user(messages)
        tool_texts = [message.content for message in messages if message.role == "tool"]
        if tool_texts and not _should_retry(user, tool_texts, tools):
            return Completion(content=_compose_answer(user, "\n\n".join(tool_texts)))
        if _is_smalltalk(user) or not tools:
            content = DIRECT_REPLY if _is_smalltalk(user) else "I don't have enough context to answer that."
            return Completion(content=content)
        query = user.strip()
        if tool_texts:
            query = " ".join(sorted(content_tokens(user))) or query
        digest = hashlib.sha256(f"{user}:{len(tool_texts)}:{query}".encode()).hexdigest()[:12]
        return Completion(
            content="",
            tool_calls=[ToolCall(id=f"call_{digest}", name="search_documents", arguments={"query": query})],
        )

    async def aclose(self) -> None:
        return None


def _embed_one(text: str, dimensions: int) -> list[float]:
    vector = [0.0] * dimensions
    found = re.findall(r"[a-z0-9]+", text.lower())
    if not found:
        vector[0] = 1.0
        return vector
    for token in found:
        digest = hashlib.sha256(token.encode()).digest()
        index = int.from_bytes(digest[:4], "little") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _last_user(messages: list[ChatMessage]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return message.content
    return ""


def _is_smalltalk(text: str) -> bool:
    return _SMALLTALK.match(text) is not None


def _should_retry(user: str, tool_texts: list[str], tools: list[ToolSpec] | None) -> bool:
    if not tools or len(tool_texts) != 1:
        return False
    passages = _PASSAGE.findall(tool_texts[0])
    if not passages:
        return True
    question = content_tokens(user)
    body = content_tokens(" ".join(passage[2] for passage in passages))
    return len(question & body) < 2


def _compose_answer(question: str, tool_text: str) -> str:
    passages = _PASSAGE.findall(tool_text)
    if not passages:
        return "I couldn't find that in the uploaded documents."
    question_tokens = content_tokens(question)
    ranked: list[tuple[int, str, str]] = []
    for number, _meta, body in passages:
        for sentence in sentences(body):
            overlap = len(question_tokens & content_tokens(sentence))
            ranked.append((overlap, number, sentence))
    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked or ranked[0][0] == 0:
        return "I couldn't find that in the uploaded documents."
    best = ranked[0][0]
    threshold = best if best < 3 else max(2, best - 1)
    picked: list[str] = []
    seen: set[str] = set()
    for overlap, number, sentence in ranked:
        if overlap < threshold:
            break
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        picked.append(f"{sentence} [{number}]")
        if len(picked) == 2:
            break
    if not picked:
        return "I couldn't find that in the uploaded documents."
    return " ".join(picked)
