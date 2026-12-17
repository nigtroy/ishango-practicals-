"""Lecture 12, Task 5: function calling - the model asks, YOUR code runs the function.

Run:  uv run --group llm python lectures/lec12_llm_fundamentals/06_function_calling.py
This loop is the seed of Lecture 13: put it inside a `while` loop and you have an agent.
"""

# %% 1. A tool is just a typed Python function with a docstring
from google.genai import types

from practicals.llm import generate


def get_exchange_rate(currency: str) -> float:
    """Return how many Ghana cedis (GHS) one unit of `currency` costs, e.g. 'USD'."""
    rates = {"USD": 12.4, "EUR": 13.5, "GBP": 15.8, "NGN": 0.0078}  # fake data for the demo
    return rates.get(currency.upper(), -1.0)


TOOLS = {"get_exchange_rate": get_exchange_rate}

config = types.GenerateContentConfig(
    tools=[get_exchange_rate],  # the SDK builds the JSON schema from the signature + docstring
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),  # we run it ourselves
)

question = "How many cedis is 250 US dollars?"
contents = [types.Content(role="user", parts=[types.Part(text=question)])]

# %% 2. Step 1: the model decides to call a tool (it does NOT run it)
resp = generate(contents, config=config)
print("Model requested:", [(c.name, c.args) for c in (resp.function_calls or [])])

# %% 3. TODO Step 2: run the requested function(s) and send the results back
# Hints:
#   - append the model's turn:        contents.append(resp.candidates[0].content)
#   - for each call in resp.function_calls:
#         result = TOOLS[call.name](**call.args)
#         contents.append(types.Content(role="user", parts=[
#             types.Part.from_function_response(name=call.name, response={"result": result})]))
#   - call generate(contents, config=config) again and print .text

# %% 4. Exercises
# a) Ask "Convert 100 EUR and 50 GBP to cedis" - how many function calls come back at once?
# b) Ask about a currency not in the dict. What does the model do with -1.0?
# c) Wrap steps 2-3 in a loop with a max of 5 steps -> you've built a ReAct agent (Lecture 13).
