
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)

PRIMARY_PROVIDER = os.getenv("PRIMARY_PROVIDER", "gemini").lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "")

ENABLE_GROQ_FALLBACK = (
    os.getenv("ENABLE_GROQ_FALLBACK", "true").lower() == "true"
)

MAX_DAILY_GEMINI_REQUESTS = int(
    os.getenv("MAX_DAILY_GEMINI_REQUESTS", "30")
)

MAX_DAILY_GROQ_REQUESTS = int(
    os.getenv("MAX_DAILY_GROQ_REQUESTS", "30")
)

MAX_OUTPUT_TOKENS = int(
    os.getenv("MAX_OUTPUT_TOKENS", "500")
)
