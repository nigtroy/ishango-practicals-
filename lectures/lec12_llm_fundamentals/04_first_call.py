"""Lecture 12, Tasks 1-2: environment setup and your first API call (google-genai SDK).

Run:  uv run --group llm python lectures/lec12_llm_fundamentals/04_first_call.py
Needs GEMINI_API_KEY in .env (copy .env.example).
"""

# %% 1. A single call
from google.genai import types

from practicals.llm import MODEL, generate, get_client

client = get_client()
resp = generate("Explain what a large language model is in one sentence.", client=client)
print(resp.text)

# %% 2. Token usage: what you are billed for
u = resp.usage_metadata
print(f"\nprompt={u.prompt_token_count}  output={u.candidates_token_count}  total={u.total_token_count}")

# %% 3. The knobs: system instruction, temperature, output length
config = types.GenerateContentConfig(
    system_instruction="You are a patient tutor for data science students in Ghana. Use local examples.",
    temperature=0.2,  # low = focused and repeatable; try 1.5 and compare
    max_output_tokens=200,
)
print("\n" + generate("What is overfitting?", client=client, config=config).text)

# %% 4. Streaming: print tokens as they arrive (what chat apps do)
for chunk in client.models.generate_content_stream(
    model=MODEL, contents="Write a haiku about Accra traffic."
):
    print(chunk.text or "", end="", flush=True)
print()

# %% 5. Exercises
# a) Run cell 3 three times at temperature 0 and three times at 1.5. What changes?
# b) Make max_output_tokens very small (10). What does the response look like?
#    Check resp.candidates[0].finish_reason.
