
import pytest

from src.agent.cache_manager import CacheManager


@pytest.fixture
def cache():
    """Create a fresh cache manager for each test."""
    return CacheManager(ttl_seconds=60, max_entries=3)


def test_cache_manager_initialization():
    cache = CacheManager()

    assert cache.ttl_seconds == 3600
    assert cache.max_entries == 100
    assert cache.get_cache_size() == 0


def test_store_and_retrieve_result(cache):
    result = {"average_salary": 50000}

    cache.set(
        "dataset_v1",
        "What is the average salary?",
        "dataset_summary",
        result,
    )

    retrieved = cache.get(
        "dataset_v1",
        "What is the average salary?",
        "dataset_summary",
    )

    assert retrieved == result


def test_cache_returns_none_for_missing_entry(cache):
    result = cache.get(
        "dataset_v1",
        "What is the average salary?",
        "dataset_summary",
    )

    assert result is None


def test_question_normalization(cache):
    result = {"count": 100}

    cache.set(
        "dataset_v1",
        "  How many rows are there?  ",
        "dataset_summary",
        result,
    )

    retrieved = cache.get(
        "dataset_v1",
        "how many rows are there?",
        "dataset_summary",
    )

    assert retrieved == result


def test_different_datasets_have_separate_cache_entries(cache):
    result = {"average": 50000}

    cache.set(
        "dataset_v1",
        "Calculate average",
        "dataset_summary",
        result,
    )

    retrieved = cache.get(
        "dataset_v2",
        "Calculate average",
        "dataset_summary",
    )

    assert retrieved is None


def test_different_questions_have_separate_cache_entries(cache):
    cache.set(
        "dataset_v1",
        "Calculate average",
        "dataset_summary",
        {"average": 50000},
    )

    retrieved = cache.get(
        "dataset_v1",
        "Calculate median",
        "dataset_summary",
    )

    assert retrieved is None


def test_different_tools_have_separate_cache_entries(cache):
    cache.set(
        "dataset_v1",
        "Analyze salary",
        "dataset_summary",
        {"average": 50000},
    )

    retrieved = cache.get(
        "dataset_v1",
        "Analyze salary",
        "outlier_detection",
    )

    assert retrieved is None


def test_different_arguments_have_separate_cache_entries(cache):
    cache.set(
        "dataset_v1",
        "Analyze salary",
        "groupby_analysis",
        {"result": 50000},
        arguments={"aggregation": "mean"},
    )

    retrieved = cache.get(
        "dataset_v1",
        "Analyze salary",
        "groupby_analysis",
        arguments={"aggregation": "sum"},
    )

    assert retrieved is None


def test_argument_order_does_not_change_cache_key(cache):
    result = {"result": 100}

    cache.set(
        "dataset_v1",
        "Analyze data",
        "groupby_analysis",
        result,
        arguments={"column": "salary", "aggregation": "mean"},
    )

    retrieved = cache.get(
        "dataset_v1",
        "Analyze data",
        "groupby_analysis",
        arguments={"aggregation": "mean", "column": "salary"},
    )

    assert retrieved == result


def test_expired_entry_returns_none(monkeypatch):
    import src.agent.cache_manager as cache_module

    current_time = [1000.0]

    monkeypatch.setattr(
        cache_module.time,
        "time",
        lambda: current_time[0],
    )

    cache = CacheManager(ttl_seconds=10)

    cache.set(
        "dataset_v1",
        "Calculate average",
        "dataset_summary",
        {"average": 50000},
    )

    current_time[0] = 1011.0

    retrieved = cache.get(
        "dataset_v1",
        "Calculate average",
        "dataset_summary",
    )

    assert retrieved is None


def test_cache_removes_expired_entries_from_size(monkeypatch):
    import src.agent.cache_manager as cache_module

    current_time = [1000.0]

    monkeypatch.setattr(
        cache_module.time,
        "time",
        lambda: current_time[0],
    )

    cache = CacheManager(ttl_seconds=10)

    cache.set(
        "dataset_v1",
        "Calculate average",
        "dataset_summary",
        {"average": 50000},
    )

    assert cache.get_cache_size() == 1

    current_time[0] = 1011.0

    assert cache.get_cache_size() == 0


def test_cache_evicts_least_recently_used_entry(cache):
    cache.set("dataset_v1", "Question 1", "tool", {"value": 1})
    cache.set("dataset_v1", "Question 2", "tool", {"value": 2})
    cache.set("dataset_v1", "Question 3", "tool", {"value": 3})

    # Access Question 1 so it becomes recently used.
    cache.get("dataset_v1", "Question 1", "tool")

    # Adding another entry should evict Question 2.
    cache.set("dataset_v1", "Question 4", "tool", {"value": 4})

    assert cache.get("dataset_v1", "Question 1", "tool") == {"value": 1}
    assert cache.get("dataset_v1", "Question 2", "tool") is None
    assert cache.get("dataset_v1", "Question 3", "tool") == {"value": 3}
    assert cache.get("dataset_v1", "Question 4", "tool") == {"value": 4}


def test_clear_removes_all_entries(cache):
    cache.set("dataset_v1", "Question 1", "tool", {"value": 1})
    cache.set("dataset_v1", "Question 2", "tool", {"value": 2})

    cache.clear()

    assert cache.get_cache_size() == 0


def test_cache_rejects_invalid_ttl():
    with pytest.raises(ValueError):
        CacheManager(ttl_seconds=0)

    with pytest.raises(ValueError):
        CacheManager(ttl_seconds=-10)


def test_cache_rejects_invalid_max_entries():
    with pytest.raises(ValueError):
        CacheManager(max_entries=0)

    with pytest.raises(ValueError):
        CacheManager(max_entries=-5)


def test_cache_rejects_empty_question(cache):
    with pytest.raises(ValueError):
        cache.set(
            "dataset_v1",
            "   ",
            "dataset_summary",
            {"result": 1},
        )


def test_cache_rejects_invalid_dataset_version(cache):
    with pytest.raises(ValueError):
        cache.set(
            "",
            "Calculate average",
            "dataset_summary",
            {"average": 50000},
        )


def test_cache_rejects_non_json_compatible_result(cache):
    with pytest.raises(ValueError):
        cache.set(
            "dataset_v1",
            "Calculate average",
            "dataset_summary",
            {"invalid": object()},
        )
