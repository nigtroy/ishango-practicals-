"""Lecture 12: tokens - what the model actually sees.

Run:  uv run --group llm python lectures/lec12_llm_fundamentals/01_tokens.py
First run downloads the tokenizer file (~2 MB).
"""

# %% 1. Text -> token ids -> text
import tiktoken

enc = tiktoken.get_encoding("o200k_base")  # the tokenizer used by recent OpenAI models

text = "The cat sat down."
ids = enc.encode(text)
print(ids)
print([enc.decode([i]) for i in ids])  # each id is a chunk of text, often a whole word plus its space

# %% 2. Same meaning, different cost: languages and code tokenize differently
samples = {
    "English": "Good morning, how are you today?",
    "Twi": "Maakye, wo ho te sɛn nnɛ?",
    "French": "Bonjour, comment allez-vous aujourd'hui ?",
    "Python": "def greet(name):\n    return f'Hello {name}!'",
    "Numbers": "3.14159265358979 + 2.71828182845904",
}
print(f"\n{'text':<9}{'chars':>6}{'tokens':>8}{'chars/token':>13}")
for name, s in samples.items():
    n = len(enc.encode(s))
    print(f"{name:<9}{len(s):>6}{n:>8}{len(s) / n:>13.1f}")

# Teaching points:
# - APIs bill and limit by tokens, not words. Text in less-represented languages
#   usually costs more tokens per word, so it is slower, pricier and uses more context window.
# - The model never sees letters, which is why counting characters or words is hard for it
#   (and why Assignment 3 asks for a Python word-count tool).

# %% 3. Exercises
# a) Tokenize "strawberry" and print each piece. Why do models struggle to count its r's?
# b) Compare "o200k_base" with the older "cl100k_base" on the Twi sentence.
# c) Gemini uses its own tokenizer: compare with response.usage_metadata in 04_first_call.py.
