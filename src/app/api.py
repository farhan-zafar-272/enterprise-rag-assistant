"""HTTP API of the application."""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.config import settings
from app.documents import chunk_pages, chunk_text
from app.pdf_reader import read_pdf_pages
from app.rag import answer_question
from app.search import VectorIndex

app = FastAPI(title="Enterprise RAG Assistant", version="0.1.0")

PDF_PATH = "data/refund_policy.pdf"
_index: VectorIndex | None = None


def get_index() -> VectorIndex:
    """Build the search index from the PDF once, on the first /ask call."""
    global _index
    if _index is None:
        pages = read_pdf_pages(PDF_PATH)
        chunks = chunk_pages(pages, source="refund_policy.pdf", size=300)
        _index = VectorIndex(chunks)
    return _index


class ChunkRequest(BaseModel):
    """Input of the /chunk endpoint."""

    text: str = Field(min_length=1)
    source: str = "api"
    size: int = Field(default=200, gt=0, le=5000)


class ChunkResponse(BaseModel):
    """One chunk returned by the API."""

    index: int
    source: str
    text: str


class AskRequest(BaseModel):
    """Input of the /ask endpoint."""

    question: str = Field(min_length=1)


class CitationResponse(BaseModel):
    """One source used for the answer."""

    source: str
    page_number: int
    text: str


class AskResponse(BaseModel):
    """The answer and the sources it came from."""

    answer: str
    citations: list[CitationResponse]


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the service is running."""
    return {"status": "ok", "environment": settings.app_env}


@app.post("/chunk")
def create_chunks(request: ChunkRequest) -> list[ChunkResponse]:
    """Split text into chunks."""
    chunks = chunk_text(request.text, source=request.source, size=request.size)
    return [
        ChunkResponse(index=item.index, source=item.source, text=item.text)
        for item in chunks
    ]


@app.post("/ask")
def ask(request: AskRequest) -> AskResponse:
    """Answer a question from the policy document, with citations."""
    result = answer_question(request.question, get_index())
    return AskResponse(
        answer=result.text,
        citations=[
            CitationResponse(source=c.source, page_number=c.page_number, text=c.text)
            for c in result.citations
        ],
    )