import json
from pathlib import Path

from evals.scoring import correctness, faithfulness, parse_judge, retrieval_hit

ROOT = Path(__file__).resolve().parents[2]


def test_correctness_is_fact_recall() -> None:
    answer = "The Harbor search API rate limit is 60 requests per minute per API key."
    assert correctness(answer, ["60 requests per minute"]) == 1
    assert correctness(answer, ["60 requests per minute", "banana"]) == 0.5
    assert correctness("Hello", []) == 1


def test_faithfulness_accepts_a_quoted_sentence() -> None:
    passage = "The indexing guidelines recommend a chunk overlap of 120 characters."
    answer = f"{passage} [1]"
    assert faithfulness(answer, [passage]) == 1
    assert faithfulness("I answer questions about the documents in your library.", []) == 1


def test_retrieval_hit_requires_the_expected_file_or_no_tool() -> None:
    assert retrieval_hit(
        expects_retrieval=True,
        expected_documents=["harbor-search-api.md"],
        retrieved_documents=["notes.txt", "harbor-search-api.md"],
        used_tool=True,
    )
    assert not retrieval_hit(
        expects_retrieval=True,
        expected_documents=["harbor-search-api.md"],
        retrieved_documents=["notes.txt"],
        used_tool=True,
    )
    assert retrieval_hit(
        expects_retrieval=False,
        expected_documents=[],
        retrieved_documents=[],
        used_tool=False,
    )
    assert not retrieval_hit(
        expects_retrieval=False,
        expected_documents=[],
        retrieved_documents=[],
        used_tool=True,
    )


def test_judge_parser_reads_json_and_rejects_prose() -> None:
    parsed = parse_judge('Here you go {"faithfulness": 0.5, "correctness": 1, "notes": "missing a date"}')
    assert parsed == (0.5, 1.0, "missing a date")
    assert parse_judge("not json") is None


def test_dataset_matches_sample_files() -> None:
    dataset = json.loads((ROOT / "backend" / "evals" / "dataset.json").read_text(encoding="utf-8"))
    sample_dir = ROOT / "docs" / "sample"
    assert len(dataset["cases"]) >= 5
    for case in dataset["cases"]:
        assert case["id"] and case["question"]
        assert isinstance(case["expected_facts"], list)
        for filename in case["expected_documents"]:
            assert (sample_dir / filename).is_file()
