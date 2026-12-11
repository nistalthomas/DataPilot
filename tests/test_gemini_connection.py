
from src.agent.gemini_provider import GeminiProvider
from src.agent.tools import TOOL_SCHEMAS


def main():
    provider = GeminiProvider()

    messages = [
        {
            "role": "user",
            "content": (
                "I want to know the average marks "
                "in my dataset."
            )
        }
    ]

    result = provider.generate_tool_plan(
        messages=messages,
        schema=TOOL_SCHEMAS
    )

    print("\nGemini tool plan:")
    print(result)


if __name__ == "__main__":
    main()
