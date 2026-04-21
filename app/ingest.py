import os
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "documents")
CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")


def load_text_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(filepath):
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks


def ingest_documents():
    logger.info(f"Loading documents from {DOCS_DIR}")

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    collection = client.get_or_create_collection(
        name="documents",
        embedding_function=ef
    )

    existing = collection.count()
    if existing > 0:
        logger.info(f"Collection already has {existing} chunks, skipping ingest")
        return collection

    all_chunks = []
    all_ids = []
    all_metadata = []

    for filename in os.listdir(DOCS_DIR):
        filepath = os.path.join(DOCS_DIR, filename)
        logger.info(f"Loading {filename}")

        if filename.endswith(".txt"):
            text = load_text_file(filepath)
        elif filename.endswith(".pdf"):
            text = load_pdf(filepath)
        else:
            logger.info(f"Skipping unsupported file type: {filename}")
            continue

        chunks = chunk_text(text)
        logger.info(f"Split {filename} into {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{filename}_chunk_{i}")
            all_metadata.append({"source": filename, "chunk": i})

    if all_chunks:
        collection.add(
            documents=all_chunks,
            ids=all_ids,
            metadatas=all_metadata
        )
        logger.info(f"Ingested {len(all_chunks)} chunks into ChromaDB")

    return collection


if __name__ == "__main__":
    ingest_documents()
    logger.info("Ingestion complete")