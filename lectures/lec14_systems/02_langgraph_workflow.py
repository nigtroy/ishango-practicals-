"""Lecture 14: a LangGraph workflow - state, nodes, edges, conditional edges.

Run:  uv run --group agents python lectures/lec14_systems/02_langgraph_workflow.py
This is the corrected version of the slide-12 code: it imports START/END, adds an entry edge and compiles.
It runs without an API key; the TODO swaps the toy nodes for LLM calls (Assignment 3 shape).
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    topic: str
    draft: str
    word_count: int
    revisions: int


def write(state: State) -> dict:
    # TODO: replace with an LLM call that writes about state["topic"]
    words = ["word"] * (600 + 200 * state["revisions"])  # toy: each revision adds 200 words
    return {"draft": " ".join(words)}


def count_words(state: State) -> dict:  # a plain Python "tool" node - LLMs can't count reliably
    return {"word_count": len(state["draft"].split())}


def review(state: State) -> dict:
    # TODO: replace with an LLM reviewer that gives feedback for the next write()
    return {"revisions": state["revisions"] + 1}


def route(state: State) -> str:
    """Conditional edge: loop back to the writer until the length is right (or we give up)."""
    if 950 <= state["word_count"] <= 1050 or state["revisions"] >= 5:
        return "done"
    return "revise"


graph = StateGraph(State)
graph.add_node("write", write)
graph.add_node("count_words", count_words)
graph.add_node("review", review)

graph.add_edge(START, "write")
graph.add_edge("write", "count_words")
graph.add_conditional_edges("count_words", route, {"revise": "review", "done": END})
graph.add_edge("review", "write")

app = graph.compile()

if __name__ == "__main__":
    final = app.invoke({"topic": "solar energy in Ghana", "draft": "", "word_count": 0, "revisions": 0})
    print(f"words={final['word_count']} after {final['revisions']} revision(s)")
    print(app.get_graph().draw_mermaid())  # paste into mermaid.live for the diagram (Assignment 3)
