"""Lecture 14: Retrieval-Augmented Generation over your own notes.

Run:  uv run --group llm --group rag python lectures/lec14_systems/01_rag.py
Put .md or .txt files in data/notes/ (e.g. your lecture notes). Without them, a small sample is used.
The first run downloads Chroma's default embedding model (~80 MB).
"""

# %% 1. Load documents
import chromadb

from practicals.llm import generate
from practicals.paths import DATA_DIR

notes_dir = DATA_DIR / "notes"
docs = (
    {p.name: p.read_text(encoding="utf-8") for p in notes_dir.glob("*.[mt][dx]t")}
    if notes_dir.exists()
    else {}
)
if not docs:
    docs = {
        "lecture13.md": "ReAct stands for Reason + Act. The agent alternates thoughts, tool calls (actions) "
        "and observations until it can answer. A step limit prevents infinite loops.",
        "lecture14.md": "LangGraph models a workflow as a graph: a shared state, nodes that update it, and "
        "edges between nodes. Conditional edges let the graph branch or loop. MCP is a standard for "
        "serving tools to any AI application through a client-server protocol.",
    }


# %% 2. Chunk: split long documents into overlapping pieces
def chunk(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split by characters. (Production systems split by tokens or by headings.)"""
    return [text[i : i + size] for i in range(0, max(len(text) - overlap, 1), size - overlap)]


# %% 3. Embed + store in a vector database
db = chromadb.PersistentClient(path=str(DATA_DIR / "chroma_db"))
col = db.get_or_create_collection("notes")  # default embedding model: all-MiniLM-L6-v2
for name, text in docs.items():
    pieces = chunk(text)
    col.upsert(
        ids=[f"{name}-{i}" for i in range(len(pieces))],
        documents=pieces,
        metadatas=[{"source": name}] * len(pieces),
    )
print(f"{col.count()} chunks indexed")

# %% 4. Retrieve: the k chunks most similar to the question
question = "What does a conditional edge do in LangGraph?"
hits = col.query(query_texts=[question], n_results=3)
for doc, meta in zip(hits["documents"][0], hits["metadatas"][0], strict=True):
    print(f"- [{meta['source']}] {doc[:80]}...")

# %% 5. TODO Generate: answer using ONLY the retrieved chunks, with citations
# context = "\n\n".join(f"[{m['source']}] {d}" for d, m in zip(hits["documents"][0], hits["metadatas"][0]))
# prompt = (f"Answer using only the context. Cite sources in [brackets]. If unsure, say so."
#           f"\n\n{context}\n\nQ: {question}")
# print(generate(prompt).text)
_ = generate  # remove this line when you implement step 5

# %% 6. Break it on purpose (each failure is a teaching example)
# a) chunk(size=50): answers lose context.   b) n_results=1: the right chunk may be missed.
# c) Ask something the notes don't cover: does the model admit it, or make something up?
