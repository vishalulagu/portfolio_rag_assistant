# PORTFOLIO RAG ASSISTANT (Mr.HIT)

A Portfolio AI assistant powered by RAG, built with **LangChain**, **LangGraph**, **FastAPI**, and **ChromaDB** to answer questions from portfolio documents (skills, projects, education, and experience).

<p align="center">
  <img src="assets/portfolio-rag-demo.gif" alt="Mr.HIT Portfolio RAG Assistant demo" width="100%">
</p>

<p >
  <b>Live demo:</b> <a href="https://vishalportfolio-ashy.vercel.app">vishalportfolio-ashy.vercel.app</a> — click the Mr.HIT avatar in the bottom-right corner and ask anything about Vishal.
</p>

## Features

- **Document Q&A (RAG):** Loads all `.txt` files from `data/` at startup, splits them into chunks, embeds them locally using Chroma's built-in ONNX `all-MiniLM-L6-v2` model (no PyTorch required), and rebuilds the ChromaDB index cleanly on every start.
- **Conversation Memory:** Maintains session chat history per `thread_id` using LangGraph's `InMemorySaver`.
- **OpenAI-Compatible Models:** Works with any OpenAI-compatible LLM provider via `BASE_URL`, `API_KEY`, and `MODEL`.
- **Production FastAPI API + CLI:** Exposes `GET /health` and rate-limited `POST /chat` via `api_server.py`, plus interactive terminal chat via `main.py`.

## Folder Structure

```text
portfolio_rag_assistant/
├── assets/
│   └── portfolio-rag-demo.gif
├── data/                   # Portfolio .txt files (gitignored)
│   ├── vishal-personal.txt
│   └── vishal-professional.txt
├── chroma_db/              # Local ChromaDB vector store (gitignored, rebuilt on start)
├── public/
│   └── favicon.ico         # Static assets
├── src/
│   ├── agent.py            # Agent setup (Mr.HIT) & memory checkpointer
│   ├── config.py           # Environment, server, CORS, chunking & path settings
│   ├── data_loader.py      # Loads & chunks data/*.txt files
│   ├── tools.py            # Agent tools (search_db, get_current_time)
│   └── vectorstore.py      # ONNX embeddings wrapper, ChromaDB rebuild & retriever
├── .env.example            # Environment variables template
├── .gitignore
├── api_server.py           # FastAPI server entrypoint
├── main.py                 # CLI entrypoint
├── pyproject.toml
└── requirements.txt
```

## Local Setup & Run

1. **Create a virtual environment & install dependencies** (Python 3.12+):
   ```bash
   # Using uv (automatically creates .venv)
   uv sync

   # Or using venv + pip
   python3 -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your values:
   ```env
   BASE_URL="your-openai-compatible-base-url"
   API_KEY="provider's-api-key"
   MODEL="model-id"
   PORT=30373
   ALLOWED_ORIGINS="https://vishalportfolio-ashy.vercel.app,http://localhost:3000,http://localhost:5173"
   ```

3. **Run the API server or CLI:**
   ```bash
   # FastAPI server
   uvicorn api_server:app --host 0.0.0.0 --port 30373

   # Or interactive CLI (/bye or /exit to quit)
   python main.py
   ```
