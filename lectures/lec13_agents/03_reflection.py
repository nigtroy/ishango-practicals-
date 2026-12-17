"""Lecture 13, Task 6 (stretch): the reflection pattern - draft, critique, revise.

Run:  uv run --group llm python lectures/lec13_agents/03_reflection.py
This previews Assignment 3's writer/reviewer agents.
"""

from practicals.llm import generate

TASK = "Write a 100-word product blurb for a solar-powered phone charger sold in Ghana."

draft = generate(TASK).text
print("DRAFT 1:\n", draft)

for round_no in range(1, 3):
    # TODO: ask the model to act as a critic and list exactly 3 concrete problems with `draft`
    critique = "..."

    # TODO: ask the model to rewrite `draft`, fixing the critique, still ~100 words
    draft = draft

    print(f"\nCRITIQUE {round_no}:\n{critique}\n\nDRAFT {round_no + 1}:\n{draft}")

# Questions to discuss:
# - Does draft 3 actually beat draft 1? How would you measure that instead of eyeballing it?
# - Use a different system_instruction (persona) for the critic. Does the feedback change?
