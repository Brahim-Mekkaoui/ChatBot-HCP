import os

import numpy as np
import pandas as pd
import pytest

from src.data_loader import DataLoader
from src.rag_engine import RAGEngine
from src.vector_store import VectorStore, tokenize

RGPH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "raw",
    "RGPH2024-Indicateurs démographiques et socioéconomiques par district.xlsx",
)


def test_tokenize_removes_accents_and_stopwords():
    assert tokenize("Le taux de chômage à Tiznit") == ["taux", "chomage", "tiznit"]


def test_vector_store_hybrid_search(tmp_path):
    store = VectorStore(persist_dir=str(tmp_path))
    store.add_documents(
        texts=["Commune de Tiznit taux de chômage 12", "Commune de Tata population 19544"],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        metadatas=[{"t": "tiznit"}, {"t": "tata"}],
    )
    res = store.search([0.7, 0.7], top_k=1, query_text="population Tata")
    assert res[0]["metadata"]["t"] == "tata"

    reloaded = VectorStore(persist_dir=str(tmp_path))
    assert reloaded.count() == 2


def test_generic_excel(tmp_path):
    path = tmp_path / "simple.xlsx"
    pd.DataFrame({"Province": ["Tiznit"], "Population": [198542]}).to_excel(path, index=False)
    docs = DataLoader(str(tmp_path)).load_all()
    assert len(docs) == 1
    assert "Province : Tiznit" in docs[0]["text"]
    assert "Population : 198 542" in docs[0]["text"]


@pytest.mark.skipif(not os.path.exists(RGPH), reason="fichier RGPH absent")
def test_rgph_loader_keeps_region_and_labels():
    docs = DataLoader(os.path.dirname(RGPH), region="Souss-Massa").load_excel(RGPH)
    territories = {d["metadata"].get("territoire") for d in docs}
    assert "Région de Souss-Massa" in territories
    assert "Province de Tiznit" in territories
    assert "Commune de Tanger" not in territories  # autre région : exclue
    tiznit = [d["text"] for d in docs if d["metadata"].get("territoire") == "Province de Tiznit"]
    assert any("Taux de chômage (%)" in t for t in tiznit)
    assert any("Population légale : 198 542" in t for t in tiznit)


class _FakeEmbedder:
    model_name = "fake"

    def encode(self, texts):
        return np.ones((1, 2), dtype=np.float32)


def test_engine_without_key_returns_message(tmp_path):
    engine = RAGEngine(VectorStore(), _FakeEmbedder(), api_key="")
    assert "GROQ_API_KEY" in engine.ask("test")["answer"]


def test_territory_matching_tolerates_spelling():
    store = VectorStore()
    metas = [
        {"territoire": "Province de Taroudannt", "niveau": "province", "sheet": "Population"},
        {"territoire": "Commune de Taroudannt", "niveau": "commune", "sheet": "Population"},
        {"territoire": "Province de Tata", "niveau": "province", "sheet": "Population"},
        {"territoire": "Ensemble du territoire national", "niveau": "national", "sheet": "Population"},
    ]
    store.add_documents([m["territoire"] for m in metas], np.ones((4, 2)), metas, save=False)
    engine = RAGEngine(store, _FakeEmbedder(), api_key="x")
    assert set(engine._match_territories("Compare Taroudant et Tata")) == {
        "Province de Taroudannt", "Province de Tata"}
    assert engine._match_territories("la commune de Taroudant") == ["Commune de Taroudannt"]
    assert engine._match_territories("population du Maroc") == ["Ensemble du territoire national"]
