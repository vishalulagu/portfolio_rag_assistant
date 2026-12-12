# Mr.HIT — Personal RAG Assistant

A personal RAG-powered AI assistant built with **LangChain**, **LangGraph**, and **ChromaDB** to answer questions from your personal documents (portfolio, skills, projects, education, and experience).

## Features

- **Document Q&A (RAG):** Loads `.txt` files from `data/`, splits them into chunks, embeds them locally using `sentence-transformers/all-MiniLM-L6-v2`, and stores them in ChromaDB.
- **Conversation Memory:** Maintains session chat history using LangGraph's `InMemorySaver`.
- **OpenAI-Compatible Models:** Works with any OpenAI-compatible LLM provider via `BASE_URL`, `API_KEY`, and `MODEL`.
- **CLI Chat:** Interactive terminal chat via `main.py`.

## Folder Structure

```text
personal_rag/
├── data/                   # Personal .txt files (gitignored)
│   ├── inbox               # Files stored for load (gitignored)
│   └── Processed           # Loaded files will automatically move here (gitignored)
├── chroma_db/              # Local ChromaDB vector store (gitignored)
├── public/
│   └── favicon.ico         # Static assets
├── src/
│   ├── agent.py            # Agent setup (Mr.HIT) & memory checkpointer
│   ├── config.py           # Environment, model, chunking & path settings
│   ├── data_loader.py      # Loads & chunks .txt files from data/
│   ├── tools.py            # Agent tools (search_db, get_current_time)
│   └── vectorstore.py      # ChromaDB initialization & similarity retriever
├── .env.example            # Environment variables template
├── .gitignore
├── app.py                  # Streamlit UI (WIP)
├── main.py                 # CLI entrypoint
├── pyproject.toml
└── requirements.txt
```

## Setup & Run

1. **Create a virtual environment & install dependencies** (Python 3.12+):
   ```bash
   # Using uv (automatically creates .venv)
   uv sync

   # Or using venv + pip
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your provider details:
   ```env
   BASE_URL="your-openai-compatible-base-url"
   API_KEY="provider's-api-key"
   MODEL="model-id"
   ```

3. **Add your data:**
   Place your `.txt` files inside the `data/` folder.

4. **Run the CLI:**
   ```bash
   python main.py
   ```
   Type `/bye` or `/exit` to quit.
