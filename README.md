\# RAG Document Assistant



An MLOps portfolio project demonstrating Retrieval Augmented Generation (RAG) — ask questions about your own documents using a local LLM.



!\[CI](https://github.com/fwill4040/rag-document-assistant/actions/workflows/ci.yml/badge.svg)



\## What it does



Upload documents and ask questions. The system retrieves relevant passages and generates accurate answers using a local LLM — no OpenAI API key needed.



\## Example



```bash

curl -X POST http://localhost:8001/ask \\

&#x20; -H "Content-Type: application/json" \\

&#x20; -d '{"question": "What MLOps tools are mentioned in the documents?"}'

```



Response:

```json

{

&#x20; "question": "What MLOps tools are mentioned in the documents?",

&#x20; "answer": "Apache Airflow",

&#x20; "sources": \["mlops\_reference.txt"]

}

```



\## Stack

\- \*\*FastAPI\*\* — REST API

\- \*\*ChromaDB\*\* — vector database for storing embeddings

\- \*\*Sentence Transformers\*\* — all-MiniLM-L6-v2 for creating embeddings

\- \*\*Flan-T5-small\*\* — local LLM for answer generation (no API key needed)

\- \*\*Docker\*\* — containerization

\- \*\*GitHub Actions\*\* — CI/CD



\## How RAG works



1\. \*\*Ingest\*\* — documents are loaded and split into chunks

2\. \*\*Embed\*\* — each chunk is converted to a vector using Sentence Transformers

3\. \*\*Store\*\* — vectors are stored in ChromaDB

4\. \*\*Retrieve\*\* — user question is embedded and similar chunks are found

5\. \*\*Generate\*\* — relevant chunks + question are sent to the LLM for an answer



\## Project structure
rag-document-assistant/
├── app/
│   ├── main.py        # FastAPI endpoints
│   ├── rag.py         # RAG engine — retrieve + generate
│   └── ingest.py      # Document loading, chunking, embedding
├── documents/         # Your documents go here
├── tests/
│   └── test_rag.py    # Unit tests
└── Dockerfile

## Run locally

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8001
```

Then open http://localhost:8001/docs for the interactive API explorer.

## Run tests

```bash
pytest tests/ -v
```

## Add your own documents

Drop any `.txt` or `.pdf` files into the `documents/` folder and restart the server. The system will automatically index them on startup.
