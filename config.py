"""Configuration — all settings from environment variables (.env file)."""

import os
from dotenv import load_dotenv

load_dotenv()

EXAM_URL: str  = os.getenv("EXAM_URL", "https://jee-image.onrender.com")
USERNAME: str  = os.getenv("EXAM_USERNAME", "")
PASSWORD: str  = os.getenv("EXAM_PASSWORD", "")

# LiteLLM model string — swap to gpt-5.2 or any vision model
MODEL: str     = os.getenv("LLM_MODEL", "groq/meta-llama/llama-4-maverick-17b-128e-instruct")

RETRY_ATTEMPTS: int  = int(os.getenv("RETRY_ATTEMPTS", "3"))
DEBUG: bool          = os.getenv("DEBUG", "false").lower() == "true"
