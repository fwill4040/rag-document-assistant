import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ingest import chunk_text, load_text_file


def test_chunk_text_basic():
    text = "A" * 1000
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert len(chunks) > 1


def test_chunk_text_empty():
    chunks = chunk_text("")
    assert chunks == []


def test_chunk_text_short():
    text = "Hello world"
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0] == "Hello world"


def test_chunk_size_respected():
    text = "A" * 2000
    chunks = chunk_text(text, chunk_size=500, overlap=0)
    for chunk in chunks:
        assert len(chunk) <= 500


def test_load_text_file():
    test_path = os.path.join(
        os.path.dirname(__file__), "..", "documents", "mlops_reference.txt"
    )
    text = load_text_file(test_path)
    assert len(text) > 100
    assert "MLOps" in text


def test_mlops_reference_has_key_terms():
    test_path = os.path.join(
        os.path.dirname(__file__), "..", "documents", "mlops_reference.txt"
    )
    text = load_text_file(test_path)
    assert "Docker" in text
    assert "Airflow" in text
    assert "Prometheus" in text