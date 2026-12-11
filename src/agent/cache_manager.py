
import hashlib
import json
import time
from collections import OrderedDict
from threading import Lock
from typing import Any, Optional


class CacheManager:
    """
    Manage temporary caching of AI analysis results.

    Features:
    - Dataset-specific cache keys
    - Normalized user questions
    - Argument-aware caching
    - Automatic expiration (TTL)
    - Maximum cache size
    - Least Recently Used (LRU) eviction
    - Thread-safe operations

    Cache is stored in memory and is cleared when the
    application restarts.
    """

    def __init__(
        self,
        ttl_seconds: int = 3600,
        max_entries: int = 100,
    ):
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, int)
            or ttl_seconds <= 0
        ):
            raise ValueError("TTL must be a positive integer.")

        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries <= 0
        ):
            raise ValueError("Maximum entries must be a positive integer.")

        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries

        # OrderedDict allows us to implement LRU eviction.
        self._cache = OrderedDict()

        # Protect cache operations from concurrent access.
        self._lock = Lock()

    @staticmethod
    def _normalize_question(question: str) -> str:
        """Normalize a question to improve cache matching."""

        if not isinstance(question, str):
            raise ValueError("Question must be a string.")

        normalized = " ".join(question.lower().split())

        if not normalized:
            raise ValueError("Question cannot be empty.")

        return normalized

    @staticmethod
    def _generate_key(
        dataset_version: str,
        question: str,
        tool_name: str,
        arguments: Optional[dict] = None,
    ) -> str:
        """
        Generate a unique cache key.

        The key depends on the dataset version, normalized
        question, tool name and tool arguments.
        """

        if not isinstance(dataset_version, str) or not dataset_version:
            raise ValueError("Dataset version must be a non-empty string.")

        if not isinstance(tool_name, str) or not tool_name:
            raise ValueError("Tool name must be a non-empty string.")

        normalized_question = CacheManager._normalize_question(question)

        if arguments is None:
            arguments = {}

        if not isinstance(arguments, dict):
            raise ValueError("Arguments must be a dictionary.")

        try:
            key_data = {
                "dataset_version": dataset_version,
                "question": normalized_question,
                "tool_name": tool_name,
                "arguments": arguments,
            }

            serialized = json.dumps(
                key_data,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )

        except (TypeError, ValueError) as error:
            raise ValueError(
                "Cache arguments must contain JSON-compatible values."
            ) from error

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def get(
        self,
        dataset_version: str,
        question: str,
        tool_name: str,
        arguments: Optional[dict] = None,
    ) -> Optional[Any]:
        """
        Retrieve a cached result.

        Returns None if the result does not exist or has expired.
        """

        key = self._generate_key(
            dataset_version,
            question,
            tool_name,
            arguments,
        )

        with self._lock:
            entry = self._cache.get(key)

            if entry is None:
                return None

            result, created_at = entry

            # Remove expired entries.
            if time.time() - created_at >= self.ttl_seconds:
                del self._cache[key]
                return None

            # Move recently accessed entry to the end.
            self._cache.move_to_end(key)

            return result

    def set(
        self,
        dataset_version: str,
        question: str,
        tool_name: str,
        result: Any,
        arguments: Optional[dict] = None,
    ) -> None:
        """Store an analysis result in the cache."""

        key = self._generate_key(
            dataset_version,
            question,
            tool_name,
            arguments,
        )

        # Ensure that cached results can safely be serialized.
        try:
            json.dumps(result, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Cached results must be JSON-compatible."
            ) from error

        with self._lock:
            # Remove an existing entry before reinserting it.
            self._cache.pop(key, None)

            # Remove expired entries to free memory.
            self._remove_expired_entries()

            # Evict the least recently used entry if full.
            while len(self._cache) >= self.max_entries:
                self._cache.popitem(last=False)

            self._cache[key] = (result, time.time())

    def _remove_expired_entries(self) -> None:
        """Remove all expired cache entries."""

        current_time = time.time()

        expired_keys = [
            key
            for key, (_, created_at) in self._cache.items()
            if current_time - created_at >= self.ttl_seconds
        ]

        for key in expired_keys:
            del self._cache[key]

    def clear(self) -> None:
        """Remove every entry from the cache."""

        with self._lock:
            self._cache.clear()

    def get_cache_size(self) -> int:
        """Return the number of currently stored cache entries."""

        with self._lock:
            self._remove_expired_entries()
            return len(self._cache)
