
import json
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Optional

from src.config import (
    MAX_DAILY_GEMINI_REQUESTS,
    MAX_DAILY_GROQ_REQUESTS,
    PROJECT_ROOT,
)


class QuotaExceededError(Exception):
    """Raised when a provider reaches its daily request limit."""


class QuotaManager:
    """
    Track and enforce daily API request limits for DataPilot providers.

    Usage counts are stored in a local JSON file so that restarting
    the application does not reset the counters.
    """

    PROVIDER_LIMITS = {
        "gemini": MAX_DAILY_GEMINI_REQUESTS,
        "groq": MAX_DAILY_GROQ_REQUESTS,
    }

    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = (
            Path(storage_path)
            if storage_path is not None
            else PROJECT_ROOT / "data" / "api_usage.json"
        )

        self._lock = Lock()
        self._usage = self._load_usage()

    def _load_usage(self) -> dict:
        """Load today's usage from the JSON file."""

        today = date.today().isoformat()

        if not self.storage_path.exists():
            return {
                "date": today,
                "providers": {
                    "gemini": 0,
                    "groq": 0,
                },
            }

        try:
            with self.storage_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if data.get("date") != today:
                return {
                    "date": today,
                    "providers": {
                        "gemini": 0,
                        "groq": 0,
                    },
                }

            providers = data.get("providers", {})

            return {
                "date": today,
                "providers": {
                    "gemini": max(0, int(providers.get("gemini", 0))),
                    "groq": max(0, int(providers.get("groq", 0))),
                },
            }

        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            # Do not silently reset usage if the file is unreadable.
            raise RuntimeError(
                "Could not read the API usage file. "
                "Please inspect or repair api_usage.json."
            )

    def _save_usage(self) -> None:
        """Persist usage counters to the JSON file."""

        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = self.storage_path.with_suffix(".tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(self._usage, file, indent=4)

        temporary_path.replace(self.storage_path)

    def _reset_if_new_day(self) -> None:
        """Reset counters when the local calendar date changes."""

        today = date.today().isoformat()

        if self._usage["date"] != today:
            self._usage = {
                "date": today,
                "providers": {
                    "gemini": 0,
                    "groq": 0,
                },
            }

            self._save_usage()

    def get_usage(self, provider: str) -> dict:
        """
        Return current usage, daily limit and remaining requests.
        """

        provider = provider.lower()

        if provider not in self.PROVIDER_LIMITS:
            raise ValueError(f"Unsupported provider: {provider}")

        with self._lock:
            self._reset_if_new_day()

            used = self._usage["providers"][provider]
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
        Record one API request.

        The request is counted before the provider API call is made,
        so failed attempts also consume the application's allowance.
        """

        provider = provider.lower()

        if provider not in self.PROVIDER_LIMITS:
            raise ValueError(f"Unsupported provider: {provider}")

        with self._lock:
            self._reset_if_new_day()

            used = self._usage["providers"][provider]
            limit = self.PROVIDER_LIMITS[provider]

            if used >= limit:
                raise QuotaExceededError(
                    f"The daily {provider} request limit has been reached."
                )

            self._usage["providers"][provider] += 1
            self._save_usage()

    def reset_usage(self, provider: Optional[str] = None) -> None:
        """
        Reset usage counters.

        Intended for testing and controlled administrative use.
        """

        with self._lock:
            self._reset_if_new_day()

            if provider is None:
                self._usage["providers"] = {
                    "gemini": 0,
                    "groq": 0,
                }
            else:
                provider = provider.lower()

                if provider not in self.PROVIDER_LIMITS:
                    raise ValueError(f"Unsupported provider: {provider}")

                self._usage["providers"][provider] = 0

            self._save_usage()
