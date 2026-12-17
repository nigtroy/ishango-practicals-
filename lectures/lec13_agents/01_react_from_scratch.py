"""Lecture 13: a ReAct agent from scratch - Reason, Act, Observe, repeat.

Run:  uv run --group llm python lectures/lec13_agents/01_react_from_scratch.py
This is 06_function_calling.py inside a loop. Everything a framework like LangChain does
for agents starts from these ~40 lines.
"""

from google.genai import types

from practicals.llm import generate


def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return {"Accra": "31C, humid", "Kumasi": "28C, light rain", "Zurich": "9C, rain"}.get(city, "unknown")


def convert_c_to_f(celsius: float) -> float:
    """Convert a temperature from Celsius to Fahrenheit."""
    return celsius * 9 / 5 + 32


TOOLS = {f.__name__: f for f in (get_weather, convert_c_to_f)}
config = types.GenerateContentConfig(
    tools=list(TOOLS.values()),
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    system_instruction="Reason step by step. Use tools for facts you do not know.",
)


def run_agent(question: str, max_steps: int = 5, verbose: bool = True) -> str:
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]

    for step in range(1, max_steps + 1):  # step limit = safety rail against infinite loops
        resp = generate(contents, config=config)
        if not resp.function_calls:  # no action requested -> final answer
            return resp.text
        contents.append(resp.candidates[0].content)  # keep the model's reasoning + action

        for call in resp.function_calls:  # ACT
            try:
                observation = TOOLS[call.name](**call.args)  # OBSERVE
            except Exception as e:  # return errors to the model instead of crashing
                observation = f"Error: {e}"
            if verbose:
                print(f"[step {step}] {call.name}({dict(call.args)}) -> {observation}")
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(name=call.name, response={"result": observation})
                    ],
                )
            )
    return "Stopped: reached the step limit without a final answer."


if __name__ == "__main__":
    print(run_agent("Is it warmer in Accra or Zurich right now? Give the difference in Fahrenheit."))

# Lab tasks (Lecture 13)
# 1. Add a third tool and a question that needs all three.
# 2. Break it: make get_weather raise an exception. Does the agent recover? (It should - see the except.)
# 3. Set max_steps=1. What happens to multi-step questions?
