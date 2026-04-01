# LLM-Powered Customer Support Automation Agent

An autonomous customer support agent built with **LangChain**, **RAG**, and **FastAPI**. It retrieves answers from a knowledge base using FAISS vector search and generates context-aware responses via an LLM.

## Architecture

```
User Query → FastAPI → LangChain RetrievalQA → FAISS Vector Store → LLM → Response
                                                      ↑
                                              Knowledge Base (docs)
```

## Tech Stack

- **LangChain** — RAG orchestration and RetrievalQA chain
- **FastAPI** — Async REST API
- **FAISS** — Vector similarity search
- **OpenAI** — LLM and embeddings (configurable)
- **MLflow** — Experiment tracking
- **Docker** — Containerized deployment

## Quick Start

```bash
# 1. Clone and setup
cp .env.example .env
# Edit .env with your OpenAI API key

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the server
uvicorn app.main:app --reload

# 4. Test it
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the transaction fees?"}'
```

## Docker Deployment

```bash
docker-compose up --build
```

This starts the API on port `8000` and MLflow UI on port `5001`.

## API Endpoints

| Method | Endpoint  | Description                          |
|--------|-----------|--------------------------------------|
| GET    | /health   | Health check and readiness status    |
| POST   | /chat     | Ask a customer support question      |
| POST   | /ingest   | Add new documents to knowledge base  |

## Testing

```bash
pytest tests/ -v
```

## Project Structure

```
├── app/
│   ├── main.py          # FastAPI application
│   ├── agent.py          # LangChain RAG agent
│   ├── vectorstore.py    # FAISS vector store manager
│   ├── config.py         # Environment configuration
│   └── models.py         # Pydantic schemas
├── data/
│   └── sample_kb.txt     # Sample knowledge base
├── tests/
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
