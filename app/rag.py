import os
import chromadb
from chromadb.utils import embedding_functions
from transformers import pipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CHROMA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")


class RAGEngine:
    def __init__(self):
        logger.info("Initializing RAG engine...")

        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        self.client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = self.client.get_or_create_collection(
            name="documents",
            embedding_function=self.ef
        )

        logger.info("Loading QA model...")
        self.qa_pipeline = pipeline(
            "text2text-generation",
            model="google/flan-t5-small",
            max_new_tokens=200
        )
        logger.info("RAG engine ready.")

    def retrieve(self, query, n_results=3):
        results = self.collection.query(
            query_texts=[query],
            n_results=min(n_results, self.collection.count())
        )
        chunks = results["documents"][0]
        sources = [m["source"] for m in results["metadatas"][0]]
        return chunks, sources

    def answer(self, question):
        if self.collection.count() == 0:
            return {
                "question": question,
                "answer": "No documents have been ingested yet.",
                "sources": []
            }

        chunks, sources = self.retrieve(question)
        context = "\n\n".join(chunks)

        prompt = f"""Answer the question based on the context below.

Context:
{context}

Question: {question}

Answer:"""

        logger.info(f"Generating answer for: {question}")
        result = self.qa_pipeline(prompt)[0]["generated_text"]

        return {
            "question": question,
            "answer": result.strip(),
            "sources": list(set(sources))
        }