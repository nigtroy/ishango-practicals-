"""One place to create the Gemini client, so every practical uses the same key, model and retry logic.

Needs:  uv sync --group llm   and a .env file with GEMINI_API_KEY (see .env.example).
"""

import os
import time

from dotenv import load_dotenv

load_dotenv()  # reads .env from the project root (or any parent folder)

MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash")


def get_client():
    """Return a google-genai client. Raises a clear error if the key is missing."""
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
    from google import genai  # imported here so the rest of the package works without the llm group

    return genai.Client()


def generate(prompt, *, client=None, model=None, config=None, retries=4):
    """Call generate_content with exponential backoff on rate limits (free tier = frequent 429s)."""
    from google.genai import errors

    client = client or get_client()
    for attempt in range(retries + 1):
        try:
            return client.models.generate_content(model=model or MODEL, contents=prompt, config=config)
        except errors.APIError as e:
            if e.code not in (429, 500, 503) or attempt == retries:
                raise
            wait = 2**attempt
            print(f"[practicals] {e.code} from API, retrying in {wait}s ...")
            time.sleep(wait)


def langchain_model_id() -> str:
    """Model string for LangChain's create_agent / init_chat_model, e.g. 'google_genai:gemini-2.5-flash'.

    LangChain's Gemini integration reads GOOGLE_API_KEY, so we copy the key across if needed.
    """
    if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
    return f"google_genai:{MODEL}"
