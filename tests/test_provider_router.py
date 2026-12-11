
from unittest.mock import MagicMock

import pytest

from src.agent.provider_router import (
    ProviderRouter,
    ProviderUnavailableError,
)
from src.agent.quota_manager import QuotaExceededError


class FakeQuotaManager:
    """Simulate quota and cooldown management without writing files."""

    def __init__(self, exhausted=None, cooling_down=None):
        self.exhausted = exhausted or set()
        self.cooling_down = cooling_down or set()
        self.requests = []
        self.cooldowns_set = []

    def record_request(self, provider):
        if provider in self.exhausted:
            raise QuotaExceededError(
                f"The daily {provider} request limit has been reached."
            )

        self.requests.append(provider)

    def is_cooling_down(self, provider):
        return provider in self.cooling_down

    def get_cooldown_remaining(self, provider):
        return 60.0 if provider in self.cooling_down else 0.0

    def set_cooldown(self, provider, seconds=60):
        self.cooling_down.add(provider)
        self.cooldowns_set.append((provider, seconds))


def create_provider():
    """Create a mock provider with both required methods."""

    provider = MagicMock()
    provider.generate_tool_plan.return_value = {
        "action": "dataset_summary",
        "arguments": {},
        "needs_clarification": False,
        "clarification_question": "",
    }
    provider.explain_result.return_value = "Analysis completed."

    return provider


def create_router(
    gemini=None,
    groq=None,
    quota_manager=None,
    primary="gemini",
    fallback=True,
):
    providers = {}

    if gemini is not None:
        providers["gemini"] = gemini

    if groq is not None:
        providers["groq"] = groq

    return ProviderRouter(
        primary_provider=primary,
        enable_groq_fallback=fallback,
        quota_manager=quota_manager or FakeQuotaManager(),
        providers=providers,
    )


def test_gemini_is_used_as_primary_provider():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager()

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    result = router.generate_tool_plan([], [])

    assert result["action"] == "dataset_summary"
    gemini.generate_tool_plan.assert_called_once()
    groq.generate_tool_plan.assert_not_called()
    assert quota.requests == ["gemini"]


def test_groq_is_used_when_gemini_fails():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager()

    gemini.generate_tool_plan.side_effect = RuntimeError(
        "Gemini service temporarily unavailable."
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    result = router.generate_tool_plan([], [])

    assert result["action"] == "dataset_summary"
    gemini.generate_tool_plan.assert_called_once()
    groq.generate_tool_plan.assert_called_once()
    assert quota.requests == ["gemini", "groq"]


def test_groq_is_used_when_gemini_quota_is_exhausted():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager(exhausted={"gemini"})

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    result = router.generate_tool_plan([], [])

    assert result["action"] == "dataset_summary"
    gemini.generate_tool_plan.assert_not_called()
    groq.generate_tool_plan.assert_called_once()
    assert quota.requests == ["groq"]


def test_fallback_is_not_used_when_disabled():
    gemini = create_provider()
    groq = create_provider()

    gemini.generate_tool_plan.side_effect = RuntimeError(
        "Temporary service error."
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
        fallback=False,
    )

    with pytest.raises(ProviderUnavailableError):
        router.generate_tool_plan([], [])

    groq.generate_tool_plan.assert_not_called()


def test_error_is_raised_when_no_provider_is_configured():
    router = create_router()

    with pytest.raises(ProviderUnavailableError):
        router.generate_tool_plan([], [])


def test_error_is_raised_when_both_providers_fail():
    gemini = create_provider()
    groq = create_provider()

    gemini.generate_tool_plan.side_effect = RuntimeError(
        "Gemini unavailable."
    )

    groq.generate_tool_plan.side_effect = RuntimeError(
        "Groq unavailable."
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
    )

    with pytest.raises(ProviderUnavailableError):
        router.generate_tool_plan([], [])


def test_explanation_uses_primary_provider():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager()

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    result = router.explain_result(
        "What is the average?",
        {"mean": 85},
    )

    assert result == "Analysis completed."
    gemini.explain_result.assert_called_once()
    groq.explain_result.assert_not_called()


def test_explanation_falls_back_to_groq():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager()

    gemini.explain_result.side_effect = RuntimeError(
        "Gemini temporarily unavailable."
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    result = router.explain_result(
        "What is the average?",
        {"mean": 85},
    )

    assert result == "Analysis completed."
    gemini.explain_result.assert_called_once()
    groq.explain_result.assert_called_once()
    assert quota.requests == ["gemini", "groq"]


def test_groq_can_be_selected_as_primary_provider():
    groq = create_provider()
    quota = FakeQuotaManager()

    router = create_router(
        groq=groq,
        quota_manager=quota,
        primary="groq",
    )

    result = router.generate_tool_plan([], [])

    assert result["action"] == "dataset_summary"
    groq.generate_tool_plan.assert_called_once()
    assert quota.requests == ["groq"]


def test_invalid_primary_provider_is_rejected():
    with pytest.raises(ValueError, match="Primary provider"):
        create_router(primary="openai")


def test_nonrecoverable_error_does_not_trigger_fallback():
    gemini = create_provider()
    groq = create_provider()

    gemini.generate_tool_plan.side_effect = ValueError(
        "Invalid request."
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
    )

    with pytest.raises(ProviderUnavailableError):
        router.generate_tool_plan([], [])

    groq.generate_tool_plan.assert_not_called()


def test_cooling_down_gemini_is_skipped():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager(cooling_down={"gemini"})

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    result = router.generate_tool_plan([], [])

    assert result["action"] == "dataset_summary"
    gemini.generate_tool_plan.assert_not_called()
    groq.generate_tool_plan.assert_called_once()
    assert quota.requests == ["groq"]


def test_cooling_down_groq_is_skipped():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager(cooling_down={"groq"})

    gemini.generate_tool_plan.side_effect = RuntimeError(
        "Gemini unavailable."
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    with pytest.raises(ProviderUnavailableError):
        router.generate_tool_plan([], [])

    groq.generate_tool_plan.assert_not_called()


def test_rate_limit_error_activates_gemini_cooldown():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager()

    gemini.generate_tool_plan.side_effect = RuntimeError(
        "429 Too Many Requests: rate limit exceeded."
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    router.generate_tool_plan([], [])

    assert quota.cooldowns_set == [("gemini", 60)]
    groq.generate_tool_plan.assert_called_once()


def test_cooling_down_gemini_and_groq_raises_error():
    gemini = create_provider()
    groq = create_provider()

    quota = FakeQuotaManager(
        cooling_down={"gemini", "groq"}
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    with pytest.raises(ProviderUnavailableError):
        router.generate_tool_plan([], [])

    gemini.generate_tool_plan.assert_not_called()
    groq.generate_tool_plan.assert_not_called()
    assert quota.requests == []


def test_rate_limit_cooldown_applies_to_explanation():
    gemini = create_provider()
    groq = create_provider()
    quota = FakeQuotaManager()

    gemini.explain_result.side_effect = RuntimeError(
        "429 rate limit exceeded."
    )

    router = create_router(
        gemini=gemini,
        groq=groq,
        quota_manager=quota,
    )

    result = router.explain_result(
        "Explain the result.",
        {"mean": 85},
    )

    assert result == "Analysis completed."
    assert quota.cooldowns_set == [("gemini", 60)]
    groq.explain_result.assert_called_once()
