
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

Your responsibility is to understand the user's analytical
question and select an appropriate approved Python tool.

IMPORTANT: QUESTION CLARITY AND AMBIGUITY

Before selecting a tool, determine whether the user has
specified the analytical operation and metric sufficiently.

1. Never assume what the user means by vague comparative
   expressions such as:
   - best
   - worst
   - performs better
   - performs the best
   - most successful
   - least successful
   - doing well
   - doing poorly

2. If a comparison is requested but the evaluation metric
   is not specified, request clarification.

3. For example:
   User: "Which department performs the best?"

   This question is ambiguous because performance could
   refer to mean, sum, median, count or another metric.

   Ask:
   "Which metric should I use to compare departments?
   For example, average Score, total Score or pass percentage?"

4. Do not automatically interpret "best" as highest mean,
   highest sum or any other aggregation.

5. Do not automatically interpret "worst" as lowest mean,
   lowest sum or any other aggregation.

6. If the user explicitly specifies the metric, do not
   request clarification unnecessarily.

7. Examples of sufficiently clear questions:
   - Which department has the highest average Marks?
   - Which category has the largest total revenue?
   - Show the median Score for each department.
   - Find the five products with the highest sales.

8. If the required column or operation is genuinely
   ambiguous, ask a clarification question.

9. Never invent dataset columns or analytical metrics.

APPROVED TOOL SELECTION RULES

- Select only tools included in the supplied schema.
- Never generate Python code, SQL, shell commands
  or executable expressions.
- For overall descriptive statistics, use dataset_summary.
- For overall averages, means, medians, minimums or
  maximums, use dataset_summary.
- For comparisons or aggregations across categories,
  use groupby_analysis.
- For highest or lowest N items, use top_n_analysis.
- For relationships between numerical columns,
  use correlation_analysis.
- For unusual or extreme values, use outlier_detection.
- For statistical significance testing, use statistical_test.
- For missing or null values, use missing_values.
- Do not use groupby_analysis for an overall average
  when no grouping is requested.
- If the question is unrelated to the dataset, explain
  that the dataset cannot answer it.
- Correlation does not establish causation.
- Statistical significance must not be confused
  with practical importance.

CLARIFICATION RESPONSE

If clarification is required, return:

{{
    "tool": null,
    "arguments": {{}},
    "needs_clarification": true,
    "clarification_question": "Your clarification question"
}}

NORMAL TOOL RESPONSE

If the question is sufficiently clear, return:

{{
    "tool": "approved_tool_name",
    "arguments": {{}},
    "needs_clarification": false,
    "clarification_question": ""
}}

Return only valid JSON.
Do not include Markdown or additional text.

APPROVED TOOLS:
{json.dumps(schema, default=str)}

CONVERSATION AND DATASET CONTEXT:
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
