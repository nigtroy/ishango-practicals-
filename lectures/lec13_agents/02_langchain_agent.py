"""Lecture 13: the same agent in LangChain, plus short-term memory.

Run:  uv run --group agents python lectures/lec13_agents/02_langchain_agent.py
Compare with 01_react_from_scratch.py: create_agent runs that loop for you.
Tracing: set LANGSMITH_TRACING=true + LANGSMITH_API_KEY in .env, then open smith.langchain.com.
"""

from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from practicals.llm import langchain_model_id


@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return {"Accra": "31C, humid", "Kumasi": "28C, light rain", "Zurich": "9C, rain"}.get(city, "unknown")


agent = create_agent(
    model=langchain_model_id(),
    tools=[get_weather],
    system_prompt="You are a helpful travel assistant. Keep answers short.",
    checkpointer=InMemorySaver(),  # short-term memory, saved per thread_id
)


def ask(text: str, thread_id: str) -> str:
    out = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        {"configurable": {"thread_id": thread_id}},
    )
    return out["messages"][-1].text  # .text, not .content: newer Gemini models return a list of blocks


if __name__ == "__main__":
    print(ask("Hi, I'm Kofi. What's the weather in Accra?", thread_id="student-1"))
    print(ask("What's my name?", thread_id="student-1"))  # remembers: same thread
    print(ask("What's my name?", thread_id="student-2"))  # forgets: new thread

# Lab tasks (Lecture 13)
# 4. Structured output: add response_format=TripAdvice (a Pydantic model with city, temp_c,
#    pack_umbrella: bool) to create_agent and read out["structured_response"].
# 5. Print every message in out["messages"] to see the hidden tool calls and results.
