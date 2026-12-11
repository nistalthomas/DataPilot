
import pytest

from src.agent.llm_client import LLMProvider


def test_abstract_provider_cannot_be_instantiated():
    """The abstract provider should not be instantiated directly."""

    with pytest.raises(TypeError):
        LLMProvider()


class MockProvider(LLMProvider):
    """A sample provider used only for testing the interface."""

    def generate_tool_plan(self, messages, schema):
        return {"tool": "dataset_summary", "arguments": {}}

    def explain_result(self, question, result):
        return "This is a test explanation."


def test_concrete_provider_can_be_instantiated():
    """A provider implementing both methods should work."""

    provider = MockProvider()

    assert isinstance(provider, LLMProvider)


def test_generate_tool_plan_method():
    """The provider should generate a structured tool plan."""

    provider = MockProvider()

    result = provider.generate_tool_plan([], [])

    assert result == {
        "tool": "dataset_summary",
        "arguments": {}
    }


def test_explain_result_method():
    """The provider should return a natural-language explanation."""

    provider = MockProvider()

    result = provider.explain_result(
        "What is the dataset summary?",
        {"rows": 100}
    )

    assert result == "This is a test explanation."
