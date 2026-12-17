# Ishango practicals

Hands-on code for the course *Designing and Deploying end-to-end Production Grade ML Applications*:
Lecture 5 (Streamlit & Gradio) and Lectures 12–14 (LLMs, agents, RAG and multi-agent systems).

## Setup (once)

1. Install uv: https://docs.astral.sh/uv/getting-started/installation/
2. Clone this repo and install the base environment:

   ```bash
   uv sync
   ```

   That creates `.venv/` with Python 3.12, the shared `practicals` package and the dev tools (IPython, Ruff, pytest).
3. Add the libraries for the lecture you're on (or everything):

   | Lecture | Command | Installs |
   | --- | --- | --- |
   | 5 – UIs | `uv sync --group ui` | gradio, streamlit, scikit-learn |
   | 12 – LLM fundamentals | `uv sync --group llm` | google-genai, tiktoken, gensim |
   | 13 – Agents | `uv sync --group llm --group agents` | + langchain, langgraph, langsmith |
   | 14 – Systems | `uv sync --group llm --group agents --group rag --group mcp` | + chromadb, mcp |
   | Everything | `uv sync --all-groups` | all of the above |

   Each `uv sync` sets the environment to exactly those groups, so list every group you want in one command.
4. API key: copy `.env.example` to `.env` and paste your key from https://aistudio.google.com/apikey.
   `.env` is git-ignored. Never commit it.

## Layout

```
lectures/
  lec05_ui/                 gradio_hello, streamlit_hello, streamlit_dashboard
  lec12_llm_fundamentals/   01_tokens  02_embeddings  03_attention  04_first_call
                            05_structured_output  06_function_calling  07_chatbot
  lec13_agents/             01_react_from_scratch  02_langchain_agent  03_reflection
  lec14_systems/            01_rag  02_langgraph_workflow  03_mcp_server
src/practicals/             shared helpers: llm.py (client, model, retry), paths.py
tests/                      smoke tests (no API key needed)
data/                       your own files (git-ignored), e.g. data/notes/ for RAG
```

Files marked `TODO` are lab tasks to complete. The rest run as-is.

## Running things

```bash
uv run python lectures/lec12_llm_fundamentals/03_attention.py
uv run streamlit run lectures/lec05_ui/streamlit_dashboard.py
uv run pytest
uv run ruff check . && uv run ruff format .
```

Every script is split into `# %%` cells, so you can also run it cell by cell in the VS Code
Interactive Window (Shift+Enter, needs the Jupyter extension) or send selections to IPython.

### Using IPython

```bash
uv run ipython
```

```python
%load_ext autoreload
%autoreload 2
from practicals.llm import generate      # shared helpers import from anywhere
%run lectures/lec13_agents/01_react_from_scratch.py
run_agent("Is it warmer in Kumasi or Accra?")
```

Because `practicals` is installed as a package (editable), imports work from any folder and
autoreload picks up your edits.

## Notes

- **Free-tier rate limits:** `practicals.llm.generate()` retries 429/503 errors with backoff.
- **Model name:** set `LLM_MODEL` in `.env`. Check AI Studio for the current Flash model.
- **LangSmith tracing (Lectures 13–14):** set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`.
- **CI:** `.github/workflows/ci.yml` runs Ruff and pytest on every push (Lecture 4).
