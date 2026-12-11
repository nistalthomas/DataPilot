
from typing import Any

from src.config import (
    PRIMARY_PROVIDER,
    ENABLE_GROQ_FALLBACK,
    GEMINI_API_KEY,
    GROQ_API_KEY,
    GEMINI_MODEL,
    GROQ_MODEL,
)

from src.agent.gemini_provider import GeminiProvider
from src.agent.groq_provider import GroqProvider
from src.agent.quota_manager import (
    QuotaManager,
    QuotaExceededError,
)


class ProviderUnavailableError(Exception):
    """Raised when no configured AI provider is available."""


class ProviderRouter:
    """
    Coordinate DataPilot's AI providers.

    Handles provider selection, daily quotas, cooldowns,
    and fallback between Gemini and Groq.
    """

    RATE_LIMIT_TERMS = (
        "429",
        "rate limit",
        "rate_limit",
        "resource_exhausted",
        "too many requests",
        "quota exceeded",
    )

    def __init__(
        self,
        primary_provider: str = PRIMARY_PROVIDER,
        enable_groq_fallback: bool = ENABLE_GROQ_FALLBACK,
        quota_manager: Any = None,
        providers: dict = None,
    ):
        self.primary_provider = primary_provider.lower()
        self.enable_groq_fallback = enable_groq_fallback

        self.quota_manager = quota_manager or QuotaManager()

        if providers is not None:
            self.providers = providers
        else:
            self.providers = {}

            if GEMINI_API_KEY and GEMINI_MODEL:
                self.providers["gemini"] = GeminiProvider()

            if GROQ_API_KEY and GROQ_MODEL:
                self.providers["groq"] = GroqProvider()

        if self.primary_provider not in ("gemini", "groq"):
            raise ValueError(
                "Primary provider must be either 'gemini' or 'groq'."
            )

    def _get_provider_order(self) -> list[str]:
        """Determine the provider order for the current request."""

        order = [self.primary_provider]

        if (
            self.primary_provider == "gemini"
            and self.enable_groq_fallback
        ):
            order.append("groq")

        return order

    def _is_rate_limit_error(self, error: Exception) -> bool:
        """Identify errors that indicate provider rate limiting."""

        message = str(error).lower()

        error_name = type(error).__name__.lower()

        if "ratelimit" in error_name or "resourceexhausted" in error_name:
            return True

        return any(
            term in message
            for term in self.RATE_LIMIT_TERMS
        )

    def _is_recoverable_error(self, error: Exception) -> bool:
        """Determine whether trying another provider is reasonable."""

        message = str(error).lower()

        non_recoverable_terms = (
            "api key is missing",
            "model is not configured",
            "invalid argument",
            "invalid request",
            "permission denied",
            "unauthorized",
            "forbidden",
            "unsupported",
        )

        if any(term in message for term in non_recoverable_terms):
            return False

        return True

    def _execute_with_fallback(self, method_name: str, *args) -> Any:
        """Execute a provider method with quota checks and cooldowns."""

        errors = []

        for provider_name in self._get_provider_order():
            provider = self.providers.get(provider_name)

            if provider is None:
                errors.append(
                    f"{provider_name}: provider is not configured."
                )
                continue

            # Skip providers that are currently cooling down.
            if self.quota_manager.is_cooling_down(provider_name):
                remaining = self.quota_manager.get_cooldown_remaining(
                    provider_name
                )

                errors.append(
                    f"{provider_name}: cooling down for "
                    f"{remaining:.1f} more seconds."
                )
                continue

            # Check and record the application-level request quota.
            try:
                self.quota_manager.record_request(provider_name)

            except QuotaExceededError as error:
                errors.append(str(error))
                continue

            # Attempt the actual provider operation.
            try:
                method = getattr(provider, method_name)
                return method(*args)

            except Exception as error:
                errors.append(
                    f"{provider_name}: {type(error).__name__}: {error}"
                )

                # Activate cooldown only for rate-limit errors.
                if self._is_rate_limit_error(error):
                    self.quota_manager.set_cooldown(
                        provider_name,
                        QuotaManager.DEFAULT_COOLDOWN_SECONDS,
                    )

                if not self._is_recoverable_error(error):
                    break

        raise ProviderUnavailableError(
            "No AI provider could complete the request. "
            + " | ".join(errors)
        )

    def generate_tool_plan(
        self,
        messages: list[dict[str, str]],
        schema: list[dict[str, Any]],
    ) -> Any:
        """Generate a tool plan using the selected provider."""

        return self._execute_with_fallback(
            "generate_tool_plan",
            messages,
            schema,
        )

    def explain_result(self, question: str, result: Any) -> str:
        """Explain verified analysis results using the selected provider."""

        return self._execute_with_fallback(
            "explain_result",
            question,
            result,
        )
