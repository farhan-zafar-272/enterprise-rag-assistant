# Enterprise RAG Assistant

[![CI](https://github.com/farhan-zafar-272/enterprise-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/farhan-zafar-272/enterprise-rag-assistant/actions/workflows/ci.yml)

A question-answering API over a policy document. It finds the most relevant parts of a PDF, asks an LLM to answer only from them, and returns the answer with citations (source file and page number). If the document does not contain the answer, it says "I don't know".

> The sample document is a fictional policy written for this project (ACME Store). It is not real company data.

## Architecture

```mermaid
flowchart LR
    A[PDF] --> B[read_pdf_pages<br/>pypdf]
    B --> C[chunk_pages<br/>page number kept]
    C --> D[Embeddings<br/>sentence-transformers, local]
    D --> E[(In-memory VectorIndex)]
    Q[Question] --> F[Embed question]
    F --> G[Top 3 chunks<br/>cosine similarity]
    E --> G
    G --> H[RAG prompt<br/>numbered context]
    H --> I[LLM API<br/>Groq, gpt-oss-20b]
    I --> J[Answer + citations]
```

## Features

- Reads a PDF page by page and keeps the page number for every chunk
- Local embeddings (no API key needed) and cosine-similarity search
- Answers only from retrieved context, with an "I don't know" rule
- Citations with source file and page number
- FastAPI endpoints: `GET /health`, `POST /chunk`, `POST /ask`
- Structured output with Pydantic validation and retry
- Settings from environment variables and `.env`, validated at startup
- 41 offline tests, no real LLM calls needed
- Evaluation script with a question set and a generated report
- Dockerfile, with the image built on every pull request by GitHub Actions

## Technology Stack

- Python 3.12, FastAPI, Pydantic and pydantic-settings
- pypdf for PDF text
- sentence-transformers (`all-MiniLM-L6-v2`) for embeddings
- Groq API (OpenAI-compatible) for the LLM
- pytest for tests
- Docker and GitHub Actions for CI

## Project Structure

```text
src/app/
├── api.py          # FastAPI endpoints
├── rag.py          # answer_question: retrieve, prompt, ask, cite
├── search.py       # in-memory VectorIndex
├── embeddings.py   # local sentence-transformers model
├── prompts.py      # RAG system prompt and prompt builder
├── llm.py          # OpenAI-compatible chat client
├── structured.py   # JSON extraction, Pydantic model, retry
├── pdf_reader.py   # PDF text, page by page
├── documents.py    # Chunk, chunk_text, chunk_pages
├── config.py       # settings from .env
└── evaluate.py     # evaluation runner and scoring
evals/questions.json  # evaluation questions
docs/evaluation.md    # generated evaluation report
tests/                # pytest tests
Dockerfile            # container image
.github/workflows/ci.yml  # tests and Docker build on every PR
```

## Installation

1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/Scripts/activate   # macOS/Linux: source .venv/bin/activate
   ```
2. Install dependencies and the project:
   ```bash
   pip install -r requirements-dev.txt
   pip install -e .
   ```
3. Create your `.env` from the template and add your key:
   ```bash
   cp .env.example .env
   ```
   Set `LLM_API_KEY` in `.env`. Never commit `.env`.
4. Put your PDF at `data/refund_policy.pdf`. The `data/` folder is git-ignored.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `APP_ENV` | `development`, `staging` or `production` | `development` |
| `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` |
| `LLM_API_KEY` | API key for the LLM provider | not set |
| `LLM_BASE_URL` | OpenAI-compatible base URL | Groq URL |
| `LLM_MODEL` | Model name | `openai/gpt-oss-20b` |
| `LLM_REASONING_EFFORT` | `low`, `medium`, `high` (reasoning models) | `low` |

Invalid values stop the app at startup with a clear error.

## Usage

Start the API:

```bash
fastapi dev src/app/api.py
```

Open `http://127.0.0.1:8000/docs` and call `POST /ask`:

```json
{"question": "How many days do I have to return a product?"}
```

Example answer:

```json
{
  "answer": "You have 14 days to return a product. [1]",
  "citations": [{"source": "refund_policy.pdf", "page_number": 1, "text": "..."}]
}
```

Refusal example, for a question the document does not answer:

```json
{"question": "Do you offer free shipping on returns?"}
```

Answer: `I don't know.`

Ask from the command line:

```bash
python -m app.ask "What is a list in Python?"
```

## Screenshots

![Answer with citations](docs/ask-answer.png)

![Refusal when the document has no answer](docs/ask-refusal.png)

## Evaluation

```bash
python -m app.evaluate
```

It runs 8 questions (5 answerable, 3 unanswerable) and writes `docs/evaluation.md`.

Latest result: **8/8 passed** (see `docs/evaluation.md`).

Scoring is keyword-based: answerable questions must contain expected keywords, and unanswerable questions must be refused. Keyword scoring can pass an answer that is wrong but contains the keyword, so the report should also be read by a person.

## Testing

```bash
pytest -q
```

Tests do not call the real LLM or download the embedding model. They use fake models and fake indexes.

## Docker

```bash
docker build -t enterprise-rag-assistant .
```

The image is built by GitHub Actions on every pull request. The `.env` file and `data/` folder are excluded from the image, so secrets and documents are not baked in. The image is not run locally in this project.

## Limitations

- The sample PDF is fictional and very small (one page).
- The index is in memory and is rebuilt on restart. There is no database yet.
- Only one document is loaded (`data/refund_policy.pdf`).
- Retrieval always returns 3 chunks, even when they are not relevant. Citations may show chunks the model did not use.
- Chunks are cut by characters, so some sentences are split across chunks.
- Evaluation is small and keyword-based.
- The Docker image is built in CI but not run locally.
- No authentication or rate limiting.

## Next Steps

- Show only the chunks the model actually cited.
- Cut chunks at sentence boundaries and add a similarity threshold.
- Store vectors in PostgreSQL with pgvector.
- Add a larger evaluation set with a human review step.
- Add authentication and rate limiting.

## Author

Farhan Zafar Kayani