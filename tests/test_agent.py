
import json

import pandas as pd
import pytest

from src.agent.cache_manager import CacheManager

from src.agent.agent import (
    process_question,
    _build_dataset_context,
    _make_json_safe,
    _parse_tool_plan,
)


class MockProvider:
    """Simulate an LLM provider without making API requests."""

    def __init__(self, plan, explanation="Here is the analysis result."):
        self.plan = plan
        self.explanation = explanation
        self.received_messages = None
        self.received_schema = None
        self.received_result = None
        self.plan_call_count = 0
        self.explanation_call_count = 0

    def generate_tool_plan(self, messages, schema):
        self.plan_call_count += 1
        self.received_messages = messages
        self.received_schema = schema
        return self.plan

    def explain_result(self, question, result):
        self.explanation_call_count += 1
        self.received_result = result
        return self.explanation


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "Subject": [
            "Physics", "Physics", "Physics",
            "Maths", "Maths", "Maths"
        ],
        "Group": ["A", "A", "A", "B", "B", "B"],
        "Marks": [70, 75, 80, 85, 90, 95],
        "Age": [21, 22, None, 23, 24, 25]
    })


@pytest.fixture
def cache_manager():
    """Provide an independent cache for every test."""
    return CacheManager()


def test_successful_question_processing(sample_dataframe, cache_manager):
    provider = MockProvider({
        "action": "groupby_analysis",
        "arguments": {
            "group_column": "Subject",
            "value_column": "Marks",
            "aggregation": "mean"
        },
        "needs_clarification": False
    })

    result = process_question(
        "What is the average mark for each subject?",
        sample_dataframe,
        provider,
        cache_manager
    )

    assert result["success"] is True
    assert result["tool_name"] == "groupby_analysis"
    assert result["needs_clarification"] is False
    assert len(result["result"]) == 2
    assert result["explanation"] == "Here is the analysis result."
    assert result["cache_hit"] is False


def test_provider_receives_dataset_context(
    sample_dataframe,
    cache_manager
):
    provider = MockProvider({
        "action": "dataset_summary",
        "arguments": {},
        "needs_clarification": False
    })

    process_question(
        "Summarise this dataset.",
        sample_dataframe,
        provider,
        cache_manager
    )

    user_message = provider.received_messages[1]["content"]
    context = json.loads(user_message)

    assert context["dataset_context"]["row_count"] == 6
    assert context["dataset_context"]["column_count"] == 4

    assert "Marks" in [
        column["name"]
        for column in context["dataset_context"]["columns"]
    ]

    # Raw dataset records must not be sent to the provider.
    assert "Physics" not in user_message
    assert "Maths" not in user_message


def test_clarification_request(sample_dataframe, cache_manager):
    provider = MockProvider({
        "action": None,
        "arguments": {},
        "needs_clarification": True,
        "clarification_question": "Which column should I analyse?"
    })

    result = process_question(
        "Analyse the relevant column.",
        sample_dataframe,
        provider,
        cache_manager
    )

    assert result["success"] is True
    assert result["needs_clarification"] is True
    assert result["message"] == "Which column should I analyse?"


def test_invalid_tool_is_rejected(sample_dataframe, cache_manager):
    provider = MockProvider({
        "action": "unknown_tool",
        "arguments": {},
        "needs_clarification": False
    })

    result = process_question(
        "Perform an analysis.",
        sample_dataframe,
        provider,
        cache_manager
    )

    assert result["success"] is False
    assert "Unknown tool" in result["message"]


def test_invalid_json_response(sample_dataframe, cache_manager):
    provider = MockProvider("This is not valid JSON")

    result = process_question(
        "Analyse this dataset.",
        sample_dataframe,
        provider,
        cache_manager
    )

    assert result["success"] is False
    assert "could not be completed" in result["message"]


def test_empty_question_is_rejected(sample_dataframe, cache_manager):
    result = process_question(
        "   ",
        sample_dataframe,
        MockProvider({}),
        cache_manager
    )

    assert result["success"] is False
    assert "valid analytical question" in result["message"]


def test_empty_dataframe_is_rejected(cache_manager):
    result = process_question(
        "Summarise this dataset.",
        pd.DataFrame(),
        MockProvider({}),
        cache_manager
    )

    assert result["success"] is False
    assert "empty" in result["message"]


def test_missing_provider_automatically_uses_router(
    sample_dataframe,
    cache_manager,
    monkeypatch
):
    mock_router = MockProvider({
        "action": "dataset_summary",
        "arguments": {},
        "needs_clarification": False
    })

    monkeypatch.setattr(
        "src.agent.agent.ProviderRouter",
        lambda: mock_router
    )

    result = process_question(
        "Summarise this dataset.",
        sample_dataframe,
        cache_manager=cache_manager
    )

    assert result["success"] is True
    assert result["tool_name"] == "dataset_summary"
    assert result["explanation"] == "Here is the analysis result."


def test_explanation_failure_uses_deterministic_fallback(
    sample_dataframe,
    cache_manager
):
    class FailingExplanationProvider(MockProvider):

        def explain_result(self, question, result):
            raise RuntimeError("Simulated provider failure")

    provider = FailingExplanationProvider({
        "action": "dataset_summary",
        "arguments": {},
        "needs_clarification": False
    })

    result = process_question(
        "Summarise this dataset.",
        sample_dataframe,
        provider,
        cache_manager
    )

    assert result["success"] is True

    assert "AI-generated explanation is currently unavailable" in (
        result["explanation"]
    )


def test_invalid_tool_plan_structure_is_rejected():
    with pytest.raises(ValueError):
        _parse_tool_plan({
            "action": "dataset_summary",
            "arguments": {},
            "unexpected_field": "not allowed"
        })


def test_clarification_requires_question():
    with pytest.raises(ValueError):
        _parse_tool_plan({
            "action": None,
            "arguments": {},
            "needs_clarification": True,
            "clarification_question": ""
        })


def test_dataset_context_does_not_contain_raw_records(sample_dataframe):
    context = _build_dataset_context(sample_dataframe)

    assert context["row_count"] == 6
    assert context["column_count"] == 4
    assert "Physics" not in str(context)

    assert "Marks" in [
        column["name"]
        for column in context["columns"]
    ]


def test_dataframe_result_is_converted_to_json_safe_value():
    dataframe = pd.DataFrame({
        "Subject": ["Physics", "Maths"],
        "Marks": [80, 90]
    })

    result = _make_json_safe(dataframe)

    assert result == [
        {"Subject": "Physics", "Marks": 80},
        {"Subject": "Maths", "Marks": 90}
    ]


def test_missing_values_are_converted_to_none():
    result = _make_json_safe({
        "value": float("nan"),
        "valid_value": 25.0
    })

    assert result["value"] is None
    assert result["valid_value"] == 25.0


def test_repeated_question_uses_cache(
    sample_dataframe,
    cache_manager
):
    provider = MockProvider({
        "action": "dataset_summary",
        "arguments": {},
        "needs_clarification": False
    })

    question = "Summarise this dataset."

    first_result = process_question(
        question,
        sample_dataframe,
        provider,
        cache_manager
    )

    second_result = process_question(
        question,
        sample_dataframe,
        provider,
        cache_manager
    )

    assert first_result["success"] is True
    assert first_result["cache_hit"] is False

    assert second_result["success"] is True
    assert second_result["cache_hit"] is True

    # Both AI stages should have been called only once.
    assert provider.plan_call_count == 1
    assert provider.explanation_call_count == 1


def test_changed_dataset_does_not_use_old_cache(
    sample_dataframe,
    cache_manager
):
    provider = MockProvider({
        "action": "dataset_summary",
        "arguments": {},
        "needs_clarification": False
    })

    question = "Summarise this dataset."

    first_result = process_question(
        question,
        sample_dataframe,
        provider,
        cache_manager
    )

    changed_dataframe = sample_dataframe.copy()
    changed_dataframe.loc[0, "Marks"] = 100

    second_result = process_question(
        question,
        changed_dataframe,
        provider,
        cache_manager
    )

    assert first_result["cache_hit"] is False
    assert second_result["cache_hit"] is False

    assert provider.plan_call_count == 2
    assert provider.explanation_call_count == 2


def test_cache_hit_does_not_call_provider(
    sample_dataframe,
    cache_manager
):
    provider = MockProvider({
        "action": "dataset_summary",
        "arguments": {},
        "needs_clarification": False
    })

    question = "Summarise this dataset."

    first_result = process_question(
        question,
        sample_dataframe,
        provider,
        cache_manager
    )

    class FailingProvider:

        def generate_tool_plan(self, messages, schema):
            raise RuntimeError("Provider should not be called.")

        def explain_result(self, question, result):
            raise RuntimeError("Provider should not be called.")

    second_result = process_question(
        question,
        sample_dataframe,
        FailingProvider(),
        cache_manager
    )

    assert first_result["success"] is True
    assert second_result["success"] is True
    assert second_result["cache_hit"] is True
    assert second_result["result"] == first_result["result"]


def test_different_questions_do_not_share_cached_responses(
    sample_dataframe,
    cache_manager
):
    provider = MockProvider({
        "action": "dataset_summary",
        "arguments": {},
        "needs_clarification": False
    })

    first_result = process_question(
        "Summarise this dataset.",
        sample_dataframe,
        provider,
        cache_manager
    )

    second_result = process_question(
        "Give me a dataset summary.",
        sample_dataframe,
        provider,
        cache_manager
    )

    assert first_result["cache_hit"] is False
    assert second_result["cache_hit"] is False

    assert provider.plan_call_count == 2
    assert provider.explanation_call_count == 2
