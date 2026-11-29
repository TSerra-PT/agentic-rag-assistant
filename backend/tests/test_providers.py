import pytest

from app.config import Settings
from app.llm.bedrock import BedrockEmbeddings, decode_converse, encode_converse_messages
from app.llm.factory import build_chat_model
from app.llm.openai_compatible import decode_completion, encode_message
from app.llm.types import ChatMessage, LLMError, ToolCall


def test_openai_round_trip_encodes_tool_calls() -> None:
    message = ChatMessage(
        role="assistant",
        content="",
        tool_calls=[ToolCall(id="call_1", name="search_documents", arguments={"query": "rate limit"})],
    )
    encoded = encode_message(message)
    assert encoded["tool_calls"][0]["function"]["name"] == "search_documents"
    completion = decode_completion(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "search_documents",
                                    "arguments": '{"query": "rate limit"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
    )
    assert completion.tool_calls[0].arguments == {"query": "rate limit"}
    assert completion.content == ""


def test_bedrock_groups_tool_results_into_one_user_turn() -> None:
    system, messages = encode_converse_messages(
        [
            ChatMessage(role="system", content="Be precise."),
            ChatMessage(role="user", content="What is the limit?"),
            ChatMessage(
                role="assistant",
                tool_calls=[ToolCall(id="tool_1", name="search_documents", arguments={"query": "limit"})],
            ),
            ChatMessage(role="tool", tool_call_id="tool_1", content="[1] (document: Notes)\n60 per minute"),
        ]
    )
    assert system == "Be precise."
    assert [message["role"] for message in messages] == ["user", "assistant", "user"]
    assert "toolResult" in messages[2]["content"][0]
    completion = decode_converse(
        {
            "output": {
                "message": {
                    "content": [
                        {"text": "It is 60 per minute."},
                        {"toolUse": {"toolUseId": "tool_2", "name": "search_documents", "input": {"query": "again"}}},
                    ]
                }
            }
        }
    )
    assert completion.content == "It is 60 per minute."
    assert completion.tool_calls[0].arguments == {"query": "again"}


def test_openai_provider_requires_a_key() -> None:
    settings = Settings(llm_provider="openai", openai_api_key=None, embedding_dimensions=384)
    with pytest.raises(LLMError):
        build_chat_model(settings)


def test_titan_v2_rejects_unsupported_dimensions() -> None:
    with pytest.raises(LLMError):
        BedrockEmbeddings(
            region="us-east-1",
            model_id="amazon.titan-embed-text-v2:0",
            dimensions=384,
        )
