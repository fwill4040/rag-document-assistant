from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.rag import RAGEngine
from app.ingest import ingest_documents
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Document Assistant",
    description="Ask questions about your documents using retrieval augmented generation",
    version="1.0.0"
)

logger.info("Ingesting documents...")
ingest_documents()

logger.info("Initializing RAG engine...")
rag = RAGEngine()


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list


@app.get("/")
def root():
    return {
        "message": "RAG Document Assistant",
        "docs": "/docs",
        "health": "/health",
        "ask": "POST /ask"
    }


@app.get("/health")
def health():
    doc_count = rag.collection.count()
    return {
        "status": "healthy",
        "chunks_indexed": doc_count,
        "model": "flan-t5-small"
    }


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    logger.info(f"Question: {request.question}")
    result = rag.answer(request.question)
    return AnswerResponse(
        question=result["question"],
        answer=result["answer"],
        sources=result["sources"]
    )


@app.get("/documents")
def list_documents():
    doc_count = rag.collection.count()
    return {
        "total_chunks": doc_count,
        "message": "Documents are indexed and ready for querying"
    }