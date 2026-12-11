
import json

import pytest

from src.agent.quota_manager import (
    QuotaManager,
    QuotaExceededError,
)


def test_new_quota_manager_starts_with_zero_usage(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    assert manager.get_usage("gemini")["used"] == 0
    assert manager.get_usage("groq")["used"] == 0


def test_get_usage_returns_correct_information(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    usage = manager.get_usage("gemini")

    assert usage["provider"] == "gemini"
    assert usage["used"] == 0
    assert usage["limit"] == 30
    assert usage["remaining"] == 30


def test_record_request_increases_usage(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    manager.record_request("gemini")

    assert manager.get_usage("gemini")["used"] == 1


def test_gemini_and_groq_usage_are_independent(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    manager.record_request("gemini")
    manager.record_request("gemini")
    manager.record_request("groq")

    assert manager.get_usage("gemini")["used"] == 2
    assert manager.get_usage("groq")["used"] == 1


def test_can_make_request_returns_true_when_quota_available(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    assert manager.can_make_request("gemini") is True


def test_quota_exceeded_raises_error(tmp_path, monkeypatch):
    monkeypatch.setitem(
        QuotaManager.PROVIDER_LIMITS,
        "gemini",
        2
    )

    manager = QuotaManager(tmp_path / "usage.json")

    manager.record_request("gemini")
    manager.record_request("gemini")

    with pytest.raises(QuotaExceededError):
        manager.record_request("gemini")

    assert manager.get_usage("gemini")["used"] == 2


def test_can_make_request_returns_false_after_limit(tmp_path, monkeypatch):
    monkeypatch.setitem(
        QuotaManager.PROVIDER_LIMITS,
        "groq",
        1
    )

    manager = QuotaManager(tmp_path / "usage.json")

    manager.record_request("groq")

    assert manager.can_make_request("groq") is False


def test_usage_persists_after_creating_new_manager(tmp_path):
    storage_path = tmp_path / "usage.json"

    first_manager = QuotaManager(storage_path)
    first_manager.record_request("gemini")
    first_manager.record_request("groq")

    second_manager = QuotaManager(storage_path)

    assert second_manager.get_usage("gemini")["used"] == 1
    assert second_manager.get_usage("groq")["used"] == 1


def test_old_date_resets_usage(tmp_path):
    storage_path = tmp_path / "usage.json"

    old_data = {
        "date": "2000-01-01",
        "providers": {
            "gemini": 10,
            "groq": 15,
        },
    }

    storage_path.write_text(
        json.dumps(old_data),
        encoding="utf-8"
    )

    manager = QuotaManager(storage_path)

    assert manager.get_usage("gemini")["used"] == 0
    assert manager.get_usage("groq")["used"] == 0


def test_reset_usage_for_one_provider(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    manager.record_request("gemini")
    manager.record_request("groq")

    manager.reset_usage("gemini")

    assert manager.get_usage("gemini")["used"] == 0
    assert manager.get_usage("groq")["used"] == 1


def test_reset_usage_for_all_providers(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    manager.record_request("gemini")
    manager.record_request("groq")

    manager.reset_usage()

    assert manager.get_usage("gemini")["used"] == 0
    assert manager.get_usage("groq")["used"] == 0


def test_unsupported_provider_raises_error(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    with pytest.raises(ValueError, match="Unsupported provider"):
        manager.get_usage("openai")


def test_corrupted_usage_file_raises_error(tmp_path):
    storage_path = tmp_path / "usage.json"
    storage_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Could not read"):
        QuotaManager(storage_path)


def test_set_cooldown_blocks_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agent.quota_manager.time.time",
        lambda: 1000.0,
    )

    manager = QuotaManager(tmp_path / "usage.json")
    manager.set_cooldown("gemini", 60)

    assert manager.is_cooling_down("gemini") is True
    assert manager.get_cooldown_remaining("gemini") == 60.0


def test_cooldown_expires_after_duration(tmp_path, monkeypatch):
    current_time = [1000.0]

    monkeypatch.setattr(
        "src.agent.quota_manager.time.time",
        lambda: current_time[0],
    )

    manager = QuotaManager(tmp_path / "usage.json")
    manager.set_cooldown("gemini", 60)

    current_time[0] = 1061.0

    assert manager.is_cooling_down("gemini") is False
    assert manager.get_cooldown_remaining("gemini") == 0.0


def test_cooldown_persists_after_creating_new_manager(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "src.agent.quota_manager.time.time",
        lambda: 1000.0,
    )

    storage_path = tmp_path / "usage.json"

    first_manager = QuotaManager(storage_path)
    first_manager.set_cooldown("gemini", 60)

    second_manager = QuotaManager(storage_path)

    assert second_manager.is_cooling_down("gemini") is True
    assert second_manager.get_cooldown_remaining("gemini") == 60.0


def test_reset_usage_does_not_clear_cooldown(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agent.quota_manager.time.time",
        lambda: 1000.0,
    )

    manager = QuotaManager(tmp_path / "usage.json")

    manager.record_request("gemini")
    manager.set_cooldown("gemini", 60)
    manager.reset_usage("gemini")

    assert manager.get_usage("gemini")["used"] == 0
    assert manager.is_cooling_down("gemini") is True


def test_clear_cooldown_allows_provider_again(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.agent.quota_manager.time.time",
        lambda: 1000.0,
    )

    manager = QuotaManager(tmp_path / "usage.json")
    manager.set_cooldown("gemini", 60)

    manager.clear_cooldown("gemini")

    assert manager.is_cooling_down("gemini") is False


def test_cooldown_rejects_invalid_duration(tmp_path):
    manager = QuotaManager(tmp_path / "usage.json")

    with pytest.raises(ValueError):
        manager.set_cooldown("gemini", 0)

    with pytest.raises(ValueError):
        manager.set_cooldown("gemini", -10)

    with pytest.raises(ValueError):
        manager.set_cooldown("gemini", True)


def test_gemini_and_groq_cooldowns_are_independent(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "src.agent.quota_manager.time.time",
        lambda: 1000.0,
    )

    manager = QuotaManager(tmp_path / "usage.json")

    manager.set_cooldown("gemini", 60)

    assert manager.is_cooling_down("gemini") is True
    assert manager.is_cooling_down("groq") is False
