
import json
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from src.agent.llm_client import LLMProvider


class GroqProvider(LLMProvider):
    """
    Groq implementation of DataPilot's common LLM provider interface.
    """

    def __init__(self, api_key: str = None, model: str = None):
        load_dotenv()

        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv("GROQ_MODEL")

        if not self.api_key:
            raise ValueError("Groq API key is missing.")

        if not self.model:
            raise ValueError("Groq model is not configured.")

        self.client = Groq(api_key=self.api_key)

    def generate_tool_plan(
        self,
        messages: list[dict[str, str]],
        schema: list[dict[str, Any]]
    ) -> dict:
        """
        Ask Groq to select an approved analytical tool.

        Groq must return JSON, not executable Python code.
        """

        prompt = f"""
You are the analytical planning assistant for DataPilot.

Your task is to select the most appropriate tool from the
approved tool list based on the user's question.

Rules:
- Select only tools included in the supplied schema.
- Never generate Python code, SQL, shell commands or expressions.
- Never invent dataset columns.
- For overall averages, means, medians, minimums or maximums,
  use dataset_summary.
- For overall descriptive statistics, use dataset_summary.
- For comparisons or aggregations across categories,
  use groupby_analysis.
- For questions asking for the highest or lowest N items,
  use top_n_analysis.
- For relationships between numerical columns,
  use correlation_analysis.
- For identifying unusual or extreme values,
  use outlier_detection.
- For statistical significance testing,
  use statistical_test.
- For questions about missing or null values,
  use missing_values.
- Do not use groupby_analysis for an overall average
  when no grouping is requested.
- Do not request clarification when an available tool
  can directly answer the question.
- Request clarification only when essential information
  is genuinely missing or ambiguous.
- If the question is unrelated to the dataset,
  do not invent an analytical operation.
- If the user implies causation, do not claim that
  correlation establishes causation.
- Return only valid JSON.

Required JSON structure:
{{
    "tool": "tool_name",
    "arguments": {{}},
    "needs_clarification": false,
    "clarification_question": null
}}

Approved tools:
{json.dumps(schema, default=str)}

Conversation and dataset context:
{json.dumps(messages, default=str)}
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=500
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Groq returned an empty tool plan.")

        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Groq returned an invalid JSON tool plan."
            ) from exc

    def explain_result(self, question: str, result: Any) -> str:
        """
        Ask Groq to explain results already calculated by Python.
        """

        prompt = f"""
You are DataPilot's data-analysis assistant.

Explain the following verified Python analysis result.

Rules:
- Use only the information provided in the result.
- Do not invent statistics, values or sample sizes.
- Do not claim correlation proves causation.
- Explain statistical significance carefully.
- Mention relevant limitations when appropriate.
- Keep the explanation clear and concise.

User question:
{question}

Verified Python result:
{json.dumps(result, default=str)}
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=500
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Groq returned an empty explanation.")

        return content.strip()
