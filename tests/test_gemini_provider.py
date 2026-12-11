
from unittest.mock import MagicMock, patch

import pytest

from src.agent.gemini_provider import GeminiProvider
from src.agent.llm_client import LLMProvider


def create_provider():
    """Create a Gemini provider without making a real API connection."""

    with patch("src.agent.gemini_provider.genai.Client"):
        return GeminiProvider(
            api_key="test-api-key",
            model="gemini-3.5-flash-lite"
        )


def test_gemini_provider_implements_interface():
    assert issubclass(GeminiProvider, LLMProvider)

    provider = create_provider()

    assert isinstance(provider, LLMProvider)


def test_gemini_provider_requires_api_key():
    with patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
        with pytest.raises(ValueError, match="API key is missing"):
            GeminiProvider(
                api_key="",
                model="gemini-3.5-flash-lite"
            )


def test_gemini_provider_requires_model():
    with patch.dict("os.environ", {"GEMINI_MODEL": ""}):
        with pytest.raises(ValueError, match="model is not configured"):
            GeminiProvider(
                api_key="test-api-key",
                model=""
            )


def test_generate_tool_plan_returns_parsed_json():
    provider = create_provider()

    mock_response = MagicMock()
    mock_response.text = (
        '{"tool": "dataset_summary", '
        '"arguments": {}, '
        '"needs_clarification": false, '
        '"clarification_question": null}'
    )

    provider.client.models.generate_content = MagicMock(
        return_value=mock_response
    )

    result = provider.generate_tool_plan(
        messages=[
            {
                "role": "user",
                "content": "What is the average marks?"
            }
        ],
        schema=[]
    )

    assert result["tool"] == "dataset_summary"
    assert result["arguments"] == {}
    assert result["needs_clarification"] is False


def test_generate_tool_plan_rejects_invalid_json():
    provider = create_provider()

    mock_response = MagicMock()
    mock_response.text = "This is not valid JSON."

    provider.client.models.generate_content = MagicMock(
        return_value=mock_response
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        provider.generate_tool_plan([], [])


def test_generate_tool_plan_rejects_empty_response():
    provider = create_provider()

    mock_response = MagicMock()
    mock_response.text = None

    provider.client.models.generate_content = MagicMock(
        return_value=mock_response
    )

    with pytest.raises(ValueError, match="empty tool plan"):
        provider.generate_tool_plan([], [])


def test_explain_result_returns_response_text():
    provider = create_provider()

    mock_response = MagicMock()
    mock_response.text = "The average marks are 85."

    provider.client.models.generate_content = MagicMock(
        return_value=mock_response
    )

    result = provider.explain_result(
        question="What are the average marks?",
        result={"mean": 85}
    )

    assert result == "The average marks are 85."


def test_explain_result_rejects_empty_response():
    provider = create_provider()

    mock_response = MagicMock()
    mock_response.text = None

    provider.client.models.generate_content = MagicMock(
        return_value=mock_response
    )

    with pytest.raises(ValueError, match="empty explanation"):
        provider.explain_result(
            question="Explain the result.",
            result={"mean": 85}
        )
