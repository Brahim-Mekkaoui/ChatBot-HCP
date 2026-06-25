import pytest
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.rag_engine import RAGEngine
import numpy as np

def test_embeddings():
    model = EmbeddingGenerator()
    embedding = model.encode("Test texte")
    assert embedding.shape[0] == 384
    assert isinstance(embedding, np.ndarray)

def test_vector_store():
    store = VectorStore(persist_dir="./test_chroma")
    store.add_documents(
        texts=["Document 1", "Document 2"],
        embeddings=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        metadatas=[{"test": 1}, {"test": 2}]
    )
    assert store.count() == 2