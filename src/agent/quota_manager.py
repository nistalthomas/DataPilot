
import json
import time
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Optional

from src.config import (
    MAX_DAILY_GEMINI_REQUESTS,
    MAX_DAILY_GROQ_REQUESTS,
    PROJECT_ROOT,
    PROVIDER_COOLDOWN_SECONDS,
)


class QuotaExceededError(Exception):
    """Raised when a provider reaches its daily request limit."""


class QuotaManager:
    """
    Track daily API request limits and provider cooldowns.

    Usage counts and cooldown timestamps are persisted locally
    so application restarts do not reset them.
    """

    PROVIDER_LIMITS = {
        "gemini": MAX_DAILY_GEMINI_REQUESTS,
        "groq": MAX_DAILY_GROQ_REQUESTS,
    }

    DEFAULT_COOLDOWN_SECONDS = PROVIDER_COOLDOWN_SECONDS

    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = (
            Path(storage_path)
            if storage_path is not None
            else PROJECT_ROOT / "data" / "api_usage.json"
        )

        self._lock = Lock()
        self._usage = self._load_usage()

    def _empty_usage(self) -> dict:
        """Create a fresh usage structure for both providers."""

        return {
            "date": date.today().isoformat(),
            "providers": {
                provider: {
                    "requests_used": 0,
                    "cooldown_until": None,
                }
                for provider in self.PROVIDER_LIMITS
            },
        }

    def _load_usage(self) -> dict:
        """Load and normalize persisted usage information."""

        today = date.today().isoformat()

        if not self.storage_path.exists():
            return self._empty_usage()

        try:
            with self.storage_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, dict):
                raise ValueError("Usage data must be a JSON object.")

            stored_providers = data.get("providers", {})

            if not isinstance(stored_providers, dict):
                raise ValueError("Provider usage must be a JSON object.")

            usage = self._empty_usage()

            for provider in self.PROVIDER_LIMITS:
                stored = stored_providers.get(provider, {})

                # Support the previous format, where provider usage
                # was stored directly as an integer.
                if isinstance(stored, int) and not isinstance(stored, bool):
                    requests_used = stored
                    cooldown_until = None

                elif isinstance(stored, dict):
                    requests_used = int(
                        stored.get("requests_used", 0)
                    )
                    cooldown_until = stored.get("cooldown_until")

                else:
                    raise ValueError("Invalid provider usage format.")

                if requests_used < 0:
                    raise ValueError("Request count cannot be negative.")

                if cooldown_until is not None:
                    cooldown_until = float(cooldown_until)

                    if cooldown_until < 0:
                        raise ValueError("Invalid cooldown timestamp.")

                usage["providers"][provider] = {
                    "requests_used": (
                        requests_used
                        if data.get("date") == today
                        else 0
                    ),
                    "cooldown_until": cooldown_until,
                }

            return usage

        except (
            OSError,
            json.JSONDecodeError,
            TypeError,
            ValueError,
            OverflowError,
        ):
            raise RuntimeError(
                "Could not read the API usage file. "
                "Please inspect or repair api_usage.json."
            )

    def _save_usage(self) -> None:
        """Save usage information using an atomic file replacement."""

        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = self.storage_path.with_suffix(".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(self._usage, file, indent=4)

        temporary_path.replace(self.storage_path)

    def _reset_if_new_day(self) -> None:
        """
        Reset daily request counters.

        Active cooldown timestamps are preserved because cooldown
        duration is independent of the daily request limit.
        """

        today = date.today().isoformat()

        if self._usage["date"] != today:
            for provider in self.PROVIDER_LIMITS:
                self._usage["providers"][provider]["requests_used"] = 0

            self._usage["date"] = today
            self._save_usage()

    def _validate_provider(self, provider: str) -> str:
        """Validate and normalize a provider name."""

        if not isinstance(provider, str):
            raise ValueError("Provider must be a string.")

        provider = provider.lower()

        if provider not in self.PROVIDER_LIMITS:
            raise ValueError(f"Unsupported provider: {provider}")

        return provider

    def get_usage(self, provider: str) -> dict:
        """Return current usage, daily limit and remaining requests."""

        provider = self._validate_provider(provider)

        with self._lock:
            self._reset_if_new_day()

            used = self._usage["providers"][provider]["requests_used"]
            limit = self.PROVIDER_LIMITS[provider]

            return {
                "provider": provider,
                "used": used,
                "limit": limit,
                "remaining": max(0, limit - used),
            }

    def can_make_request(self, provider: str) -> bool:
        """Check whether a provider has requests remaining."""

        return self.get_usage(provider)["remaining"] > 0

    def record_request(self, provider: str) -> None:
        """
        Record one API request before calling the provider.

        Failed attempts also consume the application's request allowance.
        """

        provider = self._validate_provider(provider)

        with self._lock:
            self._reset_if_new_day()

            used = self._usage["providers"][provider]["requests_used"]
            limit = self.PROVIDER_LIMITS[provider]

            if used >= limit:
                raise QuotaExceededError(
                    f"The daily {provider} request limit has been reached."
                )

            self._usage["providers"][provider]["requests_used"] += 1
            self._save_usage()

    def set_cooldown(
        self,
        provider: str,
        seconds: int = DEFAULT_COOLDOWN_SECONDS,
    ) -> None:
        """Temporarily prevent a provider from receiving new requests."""

        provider = self._validate_provider(provider)

        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or seconds <= 0
        ):
            raise ValueError("Cooldown duration must be a positive number.")

        with self._lock:
            self._reset_if_new_day()

            self._usage["providers"][provider]["cooldown_until"] = (
                time.time() + seconds
            )

            self._save_usage()

    def is_cooling_down(self, provider: str) -> bool:
        """Check whether a provider is currently cooling down."""

        return self.get_cooldown_remaining(provider) > 0

    def get_cooldown_remaining(self, provider: str) -> float:
        """Return remaining cooldown time in seconds."""

        provider = self._validate_provider(provider)

        with self._lock:
            self._reset_if_new_day()

            cooldown_until = self._usage["providers"][provider][
                "cooldown_until"
            ]

            if cooldown_until is None:
                return 0.0

            remaining = max(0.0, cooldown_until - time.time())

            if remaining == 0:
                self._usage["providers"][provider]["cooldown_until"] = None
                self._save_usage()

            return remaining

    def clear_cooldown(self, provider: str) -> None:
        """Manually clear a provider's cooldown."""

        provider = self._validate_provider(provider)

        with self._lock:
            self._reset_if_new_day()

            self._usage["providers"][provider]["cooldown_until"] = None
            self._save_usage()

    def reset_usage(self, provider: Optional[str] = None) -> None:
        """Reset request counters without changing cooldowns."""

        with self._lock:
            self._reset_if_new_day()

            if provider is None:
                for name in self.PROVIDER_LIMITS:
                    self._usage["providers"][name]["requests_used"] = 0

            else:
                provider = self._validate_provider(provider)
                self._usage["providers"][provider]["requests_used"] = 0

            self._save_usage()
