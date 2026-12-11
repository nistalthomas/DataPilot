
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE)

# AI provider configuration
PRIMARY_PROVIDER = os.getenv("PRIMARY_PROVIDER", "gemini").lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "")

ENABLE_GROQ_FALLBACK = (
    os.getenv("ENABLE_GROQ_FALLBACK", "true").lower() == "true"
)

# API request limits
MAX_DAILY_GEMINI_REQUESTS = int(
    os.getenv("MAX_DAILY_GEMINI_REQUESTS", "30")
)

MAX_DAILY_GROQ_REQUESTS = int(
    os.getenv("MAX_DAILY_GROQ_REQUESTS", "30")
)

MAX_OUTPUT_TOKENS = int(
    os.getenv("MAX_OUTPUT_TOKENS", "500")
)

# Provider cooldown configuration (seconds)
PROVIDER_COOLDOWN_SECONDS = int(
    os.getenv("PROVIDER_COOLDOWN_SECONDS", "60")
)

if PROVIDER_COOLDOWN_SECONDS <= 0:
    raise ValueError("PROVIDER_COOLDOWN_SECONDS must be greater than zero.")
