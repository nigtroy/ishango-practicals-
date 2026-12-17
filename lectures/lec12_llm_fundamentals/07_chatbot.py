"""Lecture 12, Task 6: a chatbot - with and without memory.

Run:  uv run --group llm python lectures/lec12_llm_fundamentals/07_chatbot.py   (type 'quit' to exit)
"""

from google.genai import types

from practicals.llm import generate

SYSTEM = "You are a friendly assistant for an Ishango data science course. Keep answers short."
config = types.GenerateContentConfig(system_instruction=SYSTEM)

USE_MEMORY = True  # flip to False: the bot forgets your name between turns (slide 28)

history: list[types.Content] = []

while (user := input("\nYou: ").strip()).lower() not in {"quit", "exit"}:
    turn = types.Content(role="user", parts=[types.Part(text=user)])

    # TODO: if USE_MEMORY, send history + [turn]; otherwise send only [turn]
    contents = [turn]

    resp = generate(contents, config=config)
    print("Bot:", resp.text)

    # TODO: if USE_MEMORY, append both `turn` and the model's reply to history
    #       (the reply is resp.candidates[0].content)

# Exercises
# a) Tell it your name, then ask "what's my name?" with USE_MEMORY on and off.
# b) Print the token count each turn (resp.usage_metadata.prompt_token_count). Why does it grow?
# c) Keep only the last 6 messages of history. What does the bot forget, and when?
# d) Compare with the SDK's built-in version: chat = client.chats.create(model=MODEL); chat.send_message(...)
