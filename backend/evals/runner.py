import asyncio
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db import dispose_engine, get_sessionmaker
from app.llm.factory import aclose_providers, get_chat_model, get_embeddings
from app.llm.types import ChatMessage, ChatModel
from app.log_setup import configure_logging
from app.services.agent import Agent
from app.services.ingestion import IngestionService
from app.services.retrieval import RetrievalService
from evals.scoring import correctness, faithfulness, parse_judge, retrieval_hit

DATASET_PATH = Path(__file__).with_name("dataset.json")
REPORT_DIR = Path(__file__).parent / "reports"

# Fake mode is deterministic. These floors keep a broken retriever or answerer
# from looking green in CI. Real-model runs use the same floors.
MIN_HIT_RATE = 1.0
MIN_CORRECTNESS = 1.0
MIN_FAITHFULNESS = 0.8

JUDGE_PROMPT = """You grade a retrieval-augmented answer.

Question:
{question}

Expected facts (all of them should be present, and none should be contradicted):
{facts}

Retrieved passages:
{passages}

Answer:
{answer}

Return JSON only, with no markdown:
{{"faithfulness": <float 0 to 1>, "correctness": <float 0 to 1>, "notes": "<one sentence>"}}

faithfulness: 1 when every claim in the answer is supported by the passages, otherwise lower.
correctness: the fraction of expected facts that the answer states without contradicting them.
If there are no passages because the question did not need documents, score faithfulness as 1
when the answer does not invent document facts.
"""


@dataclass
class CaseResult:
    id: str
    question: str
    hit: bool
    faithfulness: float
    correctness: float
    grader: str
    notes: str
    answer: str
    retrieved_documents: list[str]
    used_tool: bool


def main() -> int:
    return asyncio.run(run())


async def run() -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))["cases"]
    try:
        await _index_samples()
        results = await _evaluate(cases)
    finally:
        await aclose_providers()
        await dispose_engine()

    hit_rate = _mean([1.0 if result.hit else 0.0 for result in results])
    faith = _mean([result.faithfulness for result in results])
    correct = _mean([result.correctness for result in results])
    passed = hit_rate + 1e-9 >= MIN_HIT_RATE and correct + 1e-9 >= MIN_CORRECTNESS and faith + 1e-9 >= MIN_FAITHFULNESS
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "grader": "llm" if settings.llm_provider != "fake" else "heuristic",
        "cases": len(results),
        "retrieval_hit_rate": round(hit_rate, 4),
        "faithfulness": round(faith, 4),
        "correctness": round(correct, 4),
        "passed": passed,
        "thresholds": {
            "retrieval_hit_rate": MIN_HIT_RATE,
            "faithfulness": MIN_FAITHFULNESS,
            "correctness": MIN_CORRECTNESS,
        },
        "results": [asdict(result) for result in results],
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "latest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (REPORT_DIR / "latest.md").write_text(_markdown(payload), encoding="utf-8")
    print(f"Wrote {REPORT_DIR / 'latest.md'}")
    print(
        "hit-rate {hit:.2f}  faithfulness {faith:.2f}  correctness {correct:.2f}  {status}".format(
            hit=hit_rate,
            faith=faith,
            correct=correct,
            status="PASS" if passed else "FAIL",
        )
    )
    return 0 if passed else 1


async def _index_samples() -> None:
    settings = get_settings()
    directory = Path(settings.sample_docs_dir)
    try:
        files = await asyncio.to_thread(_sample_files, directory)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    session_factory = get_sessionmaker()
    async with session_factory() as session:
        service = IngestionService(session, get_embeddings(), settings)
        for filename, data in files:
            await service.ingest_bytes(
                filename=filename,
                media_type=_media_type(filename),
                data=data,
            )
            await session.commit()


async def _evaluate(cases: list[dict[str, object]]) -> list[CaseResult]:
    settings = get_settings()
    chat = get_chat_model()
    judge = chat if settings.llm_provider != "fake" else None
    results: list[CaseResult] = []
    session_factory = get_sessionmaker()
    async with session_factory() as session:
        agent = Agent(
            chat=chat,
            retrieval=RetrievalService(session, get_embeddings(), settings),
            settings=settings,
        )
        for case in cases:
            results.append(await _run_case(agent, case, judge))
        await session.rollback()
    return results


async def _run_case(
    agent: Agent,
    case: dict[str, object],
    judge: ChatModel | None,
) -> CaseResult:
    question = str(case["question"])
    expected_facts = _string_list(case["expected_facts"])
    expected_documents = _string_list(case["expected_documents"])
    expects_retrieval = bool(case.get("expects_retrieval", True))

    answer_parts: list[str] = []
    used_tool = False
    citations: list[object] = []
    async for event in agent.run(question, history=[]):
        if event.type == "tool_call":
            used_tool = True
        elif event.type == "token" and event.text:
            answer_parts.append(event.text)
        elif event.type == "done":
            citations = list(event.citations or [])
    answer = "".join(answer_parts).strip()
    retrieved = [str(getattr(chunk, "filename", "")) for chunk in citations]
    passages = [str(getattr(chunk, "content", "")) for chunk in citations]
    hit = retrieval_hit(
        expects_retrieval=expects_retrieval,
        expected_documents=expected_documents,
        retrieved_documents=retrieved,
        used_tool=used_tool,
    )
    heuristic_faith = faithfulness(answer, passages)
    heuristic_correct = correctness(answer, expected_facts)
    grader = "heuristic"
    notes = ""
    faith = heuristic_faith
    correct = heuristic_correct
    if judge is not None:
        judged = await _llm_judge(judge, question, expected_facts, passages, answer)
        if judged is None:
            notes = "LLM judge output was not valid JSON; heuristic scores were kept."
        else:
            faith, correct, notes = judged
            grader = "llm"
    return CaseResult(
        id=str(case["id"]),
        question=question,
        hit=hit,
        faithfulness=round(faith, 4),
        correctness=round(correct, 4),
        grader=grader,
        notes=notes,
        answer=answer,
        retrieved_documents=retrieved,
        used_tool=used_tool,
    )


async def _llm_judge(
    chat: ChatModel,
    question: str,
    facts: list[str],
    passages: list[str],
    answer: str,
) -> tuple[float, float, str] | None:
    prompt = JUDGE_PROMPT.format(
        question=question,
        facts="\n".join(f"- {fact}" for fact in facts) or "(none)",
        passages="\n\n".join(passages) or "(none)",
        answer=answer or "(empty)",
    )
    completion = await chat.complete([ChatMessage(role="user", content=prompt)], tools=None)
    return parse_judge(completion.content)


def _markdown(payload: Mapping[str, Any]) -> str:
    results = payload["results"]
    assert isinstance(results, list)
    lines = [
        "# Eval report",
        "",
        f"- Generated: {payload['generated_at']}",
        f"- LLM provider: {payload['llm_provider']}",
        f"- Embedding provider: {payload['embedding_provider']}",
        f"- Grader: {payload['grader']}",
        f"- Cases: {payload['cases']}",
        f"- Retrieval hit-rate: {payload['retrieval_hit_rate']}",
        f"- Faithfulness: {payload['faithfulness']}",
        f"- Correctness: {payload['correctness']}",
        f"- Result: {'PASS' if payload['passed'] else 'FAIL'}",
        "",
        "| id | hit | faithfulness | correctness | retrieved |",
        "| --- | --- | --- | --- | --- |",
    ]
    for result in results:
        assert isinstance(result, dict)
        retrieved = ", ".join(result["retrieved_documents"]) or "—"
        lines.append(
            "| {id} | {hit} | {faith} | {correct} | {retrieved} |".format(
                id=result["id"],
                hit="yes" if result["hit"] else "no",
                faith=result["faithfulness"],
                correct=result["correctness"],
                retrieved=retrieved.replace("|", "/"),
            )
        )
    lines.extend(["", "## Answers", ""])
    for result in results:
        assert isinstance(result, dict)
        lines.append(f"### {result['id']}")
        lines.append("")
        lines.append(f"Q: {result['question']}")
        lines.append("")
        lines.append(result["answer"] or "(empty)")
        if result["notes"]:
            lines.append("")
            lines.append(f"Notes: {result['notes']}")
        lines.append("")
    return "\n".join(lines)


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        raise TypeError("dataset list field was not a list")
    return [str(item) for item in value]


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _sample_files(directory: Path) -> list[tuple[str, bytes]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"No sample documents in {directory}")
    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt", ".pdf"}
    )
    if not files:
        raise FileNotFoundError(f"No sample documents in {directory}")
    return [(path.name, path.read_bytes()) for path in files]


def _media_type(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix in {".md", ".markdown"}:
        return "text/markdown"
    return "text/plain"
