
from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """
    Common interface for all DataPilot language model providers.

    Every provider must implement:
    1. generate_tool_plan()
    2. explain_result()
    """

    @abstractmethod
    def generate_tool_plan(
        self,
        messages: list[dict[str, str]],
        schema: list[dict[str, Any]]
    ) -> Any:
        """
        Generate a structured analytical tool plan.

        Args:
            messages: Conversation instructions and dataset context.
            schema: Approved analytical tool definitions.

        Returns:
            A structured tool plan or a JSON response.
        """
        raise NotImplementedError

    @abstractmethod
    def explain_result(
        self,
        question: str,
        result: Any
    ) -> str:
        """
        Generate a natural-language explanation of verified results.

        Args:
            question: Original user question.
            result: Result calculated by the Python analysis functions.

        Returns:
            A concise explanation of the result.
        """
        raise NotImplementedError
