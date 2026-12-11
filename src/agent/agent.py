
import hashlib
import json
from typing import Any

import pandas as pd

from src.agent.tools import TOOL_SCHEMAS, execute_tool
from src.agent.provider_router import (
    ProviderRouter,
    ProviderUnavailableError,
)
from src.agent.cache_manager import CacheManager


SYSTEM_PROMPT = """
You are the analytical assistant for DataPilot.

Your task is to understand the user's question and select one approved
analysis tool from the supplied tool registry.

STRICT RULES:
1. Select only tools present in the supplied registry.
2. Never generate Python code, SQL, shell commands, or arbitrary instructions.
3. Use only the supplied dataset column names.
4. Never invent numerical results.
5. If the question is unrelated to the dataset, request clarification
   or explain that the dataset cannot answer it.
6. If a column or requested operation is ambiguous, ask the user
   for clarification instead of guessing.
7. If the user asks about causation, remember that correlation alone
   cannot establish causation.
8. Do not assume that a statistical test proves a hypothesis.

Return only a valid JSON object using this structure:

{
    "action": "approved_tool_name",
    "arguments": {},
    "needs_clarification": false,
    "clarification_question": ""
}

If clarification is required, use:

{
    "action": null,
    "arguments": {},
    "needs_clarification": true,
    "clarification_question": "Your question here"
}

Only Python analysis results are numerical evidence.
The dataset profile is context, not a source of invented answers.
"""


# Shared cache instance.
# This allows cached responses to survive between questions
# during the lifetime of the application.
_DEFAULT_CACHE_MANAGER = CacheManager()


def _build_dataset_context(dataframe: pd.DataFrame) -> dict:
    """
    Build a compact dataset description for the LLM.

    Raw dataset records are never included.
    """

    columns = []

    for column in dataframe.columns:
        missing_count = int(dataframe[column].isna().sum())

        columns.append({
            "name": str(column),
            "dtype": str(dataframe[column].dtype),
            "missing_count": missing_count,
            "missing_percentage": round(
                missing_count / len(dataframe) * 100,
                2
            )
        })

    return {
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "columns": columns
    }


def _get_dataset_fingerprint(dataframe: pd.DataFrame) -> str:
    """
    Generate a fingerprint representing the current dataset.

    The fingerprint changes when dataset values, columns,
    data types or index values change.

    Raw dataset records are never sent to an AI provider.
    """

    metadata = {
        "columns": [str(column) for column in dataframe.columns],
        "dtypes": [str(dtype) for dtype in dataframe.dtypes],
        "shape": list(dataframe.shape),
    }

    metadata_bytes = json.dumps(
        metadata,
        sort_keys=True
    ).encode("utf-8")

    try:
        dataframe_hash = pd.util.hash_pandas_object(
            dataframe,
            index=True
        ).values.tobytes()

    except (TypeError, ValueError) as error:
        raise ValueError(
            "Could not generate a fingerprint for this dataset."
        ) from error

    digest = hashlib.sha256()
    digest.update(metadata_bytes)
    digest.update(dataframe_hash)

    return digest.hexdigest()


def _parse_tool_plan(response: Any) -> dict:
    """
    Parse and validate the basic structure of an LLM tool plan.

    Supports both provider response formats:
    - action
    - tool

    The returned structure always uses the canonical 'action' key.
    """

    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError as error:
            raise ValueError(
                "The AI returned an invalid JSON response."
            ) from error

    if not isinstance(response, dict):
        raise ValueError("The AI response must be a JSON object.")

    allowed_keys = {
        "action",
        "tool",
        "arguments",
        "needs_clarification",
        "clarification_question"
    }

    if set(response.keys()) - allowed_keys:
        raise ValueError("The AI response contains unexpected fields.")

    if "action" in response and "tool" in response:
        raise ValueError(
            "The AI response cannot contain both action and tool."
        )

    needs_clarification = response.get(
        "needs_clarification",
        False
    )

    if not isinstance(needs_clarification, bool):
        raise ValueError("Invalid clarification status.")

    clarification_question = response.get(
        "clarification_question",
        ""
    )

    if clarification_question is None:
        clarification_question = ""

    if not isinstance(clarification_question, str):
        raise ValueError("Invalid clarification question.")

    if needs_clarification:
        if not clarification_question.strip():
            raise ValueError(
                "A clarification question must be provided."
            )

        return {
            "action": None,
            "arguments": {},
            "needs_clarification": True,
            "clarification_question": clarification_question.strip()
        }

    action = response.get("action", response.get("tool"))
    arguments = response.get("arguments")

    if not isinstance(action, str) or not action.strip():
        raise ValueError("The AI did not select a valid tool.")

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    return {
        "action": action.strip(),
        "arguments": arguments,
        "needs_clarification": False,
        "clarification_question": ""
    }


def _make_json_safe(value: Any) -> Any:
    """
    Convert analysis results into JSON-compatible Python values.

    Handles DataFrames, Series, NumPy values and missing values.
    """

    if isinstance(value, pd.DataFrame):
        return [
            _make_json_safe(record)
            for record in value.to_dict(orient="records")
        ]

    if isinstance(value, pd.Series):
        return _make_json_safe(value.to_dict())

    if isinstance(value, dict):
        return {
            str(key): _make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_make_json_safe(item) for item in value]

    if hasattr(value, "item") and callable(value.item):
        try:
            return _make_json_safe(value.item())
        except (ValueError, TypeError):
            pass

    if value is None:
        return None

    if isinstance(value, float):
        if pd.isna(value) or value in (float("inf"), float("-inf")):
            return None

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    if isinstance(value, str):
        return value

    if pd.isna(value):
        return None

    if isinstance(value, (int, float, bool)):
        return value

    return str(value)


def _build_deterministic_explanation(
    tool_name: str,
    result: Any
) -> str:
    """
    Provide a basic explanation when the LLM is unavailable.

    This function does not generate or invent analytical values.
    """

    return (
        f"The analysis using '{tool_name}' was completed successfully. "
        "The verified Python results are available for review below. "
        "AI-generated explanation is currently unavailable."
    )


def process_question(
    question: str,
    dataframe: pd.DataFrame,
    provider: Any = None,
    cache_manager: CacheManager = None,
) -> dict:
    """
    Process a user's analytical question.

    Workflow:
    1. Validate the question and dataframe.
    2. Generate a fingerprint of the current dataset.
    3. Check whether a complete response is already cached.
    4. Initialize the provider if no cached response exists.
    5. Generate and validate the analytical tool plan.
    6. Execute the approved tool locally using Python.
    7. Explain the verified result.
    8. Cache the complete successful response.
    9. Use deterministic explanation if AI explanation fails.
    """

    if not isinstance(question, str) or not question.strip():
        return {
            "success": False,
            "message": "Please enter a valid analytical question."
        }

    if not isinstance(dataframe, pd.DataFrame):
        return {
            "success": False,
            "message": "A valid pandas DataFrame is required."
        }

    if dataframe.empty:
        return {
            "success": False,
            "message": "The dataset is empty."
        }

    active_cache = (
        cache_manager
        if cache_manager is not None
        else _DEFAULT_CACHE_MANAGER
    )

    normalized_question = question.strip()

    try:
        # Stage 1: Generate a fingerprint for the current dataset.
        dataset_version = _get_dataset_fingerprint(dataframe)

        # Stage 2: Check whether the complete response is cached.
        cached_response = active_cache.get(
            dataset_version=dataset_version,
            question=normalized_question,
            tool_name="complete_response",
            arguments={}
        )

        if cached_response is not None:
            cached_response = dict(cached_response)
            cached_response["cache_hit"] = True
            return cached_response

        # Stage 3: Initialize the provider only after a cache miss.
        active_provider = provider

        if active_provider is None:
            active_provider = ProviderRouter()

        dataset_context = _build_dataset_context(dataframe)

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": json.dumps({
                    "question": normalized_question,
                    "dataset_context": dataset_context
                })
            }
        ]

        # Stage 4: Generate an analytical tool plan.
        raw_plan = active_provider.generate_tool_plan(
            messages,
            TOOL_SCHEMAS
        )

        plan = _parse_tool_plan(raw_plan)

        if plan["needs_clarification"]:
            return {
                "success": True,
                "needs_clarification": True,
                "message": plan["clarification_question"],
                "cache_hit": False
            }

        # Stage 5: Validate and execute the selected tool locally.
        execution = execute_tool(
            dataframe,
            plan["action"],
            plan["arguments"]
        )

        if not execution["success"]:
            return {
                "success": False,
                "tool_name": plan["action"],
                "message": execution["error"]
            }

        safe_result = _make_json_safe(execution["result"])

        # Stage 6: Explain the verified Python result.
        try:
            explanation = active_provider.explain_result(
                normalized_question,
                safe_result
            )

            if (
                not isinstance(explanation, str)
                or not explanation.strip()
            ):
                explanation = _build_deterministic_explanation(
                    plan["action"],
                    safe_result
                )

        except Exception:
            explanation = _build_deterministic_explanation(
                plan["action"],
                safe_result
            )

        response = {
            "success": True,
            "needs_clarification": False,
            "tool_name": plan["action"],
            "arguments": plan["arguments"],
            "result": safe_result,
            "explanation": explanation,
            "cache_hit": False
        }

        # Stage 7: Store the complete successful response.
        active_cache.set(
            dataset_version=dataset_version,
            question=normalized_question,
            tool_name="complete_response",
            arguments={},
            result=response
        )

        return response

    except ProviderUnavailableError:
        return {
            "success": False,
            "message": (
                "Both configured AI providers are currently unavailable "
                "or their application request limits have been reached. "
                "Please try again later or use the manual analysis tools."
            )
        }

    except Exception:
        return {
            "success": False,
            "message": (
                "The AI analysis could not be completed. "
                "Please try rephrasing your question."
            )
        }
