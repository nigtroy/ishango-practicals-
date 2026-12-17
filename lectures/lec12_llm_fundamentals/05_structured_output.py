"""Lecture 12, Task 4: structured output - get typed data back, not free text.

Run:  uv run --group llm python lectures/lec12_llm_fundamentals/05_structured_output.py
"""

# %% 1. Describe the shape you want with Pydantic
from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from practicals.llm import generate


class Review(BaseModel):
    product: str
    sentiment: Literal["positive", "neutral", "negative"]
    rating: int = Field(ge=1, le=5, description="Star rating implied by the review")
    issues: list[str] = Field(description="Specific problems mentioned, empty if none")


config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=Review)

text = "Bought the Tecno Spark last month. Camera is great for the price but battery dies by 3pm."
resp = generate(f"Extract a structured review from: {text}", config=config)

review: Review = resp.parsed  # already a Review object - no json.loads, no regex
print(review)
print(review.sentiment, review.issues)

# %% 2. Batch: many reviews -> a DataFrame
import pandas as pd  # noqa: E402

reviews = [
    "Laptop arrived fast, works perfectly. Five stars.",
    "Charger stopped working after a week. Seller didn't reply.",
    "Okay phone. Nothing special, nothing terrible.",
]
rows = [
    generate(f"Extract a structured review from: {r}", config=config).parsed.model_dump() for r in reviews
]
print(pd.DataFrame(rows))

# %% 3. Format is guaranteed - content is not
# The schema guarantees the output PARSES. It does not guarantee the values are RIGHT.
tricky = "Not bad at all, honestly, though I wouldn't buy it again."
print(generate(f"Extract a structured review from: {tricky}", config=config).parsed)
# Is that sentiment/rating defensible? Validation of values is still your job.

# %% 4. Exercises
# a) Add a field `language: str` and feed it a review in Twi or French.
# b) Make `rating` a float and see if the model starts giving 4.5s.
