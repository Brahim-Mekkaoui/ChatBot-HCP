"""
Base vectorielle légère (NumPy) avec recherche hybride :
similarité cosinus des embeddings + score lexical BM25.

Le BM25 aide beaucoup pour les noms propres (communes, provinces) et les
libellés exacts d'indicateurs, que les embeddings seuls retrouvent mal.
"""

import json
import logging
import math
import os
import re
import unicodedata
import uuid
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "ou", "au", "aux", "en", "a",
    "pour", "par", "sur", "dans", "avec", "sans", "est", "sont", "quel", "quelle", "quels",
    "quelles", "combien", "donne", "donner", "moi", "ce", "cette", "ces", "qui", "que", "quoi",
    "il", "elle", "y", "l", "d", "s", "the", "of", "me", "nous", "vous", "je", "on", "plus",
}


def tokenize(text: str) -> List[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in _STOPWORDS and len(t) > 1]


class VectorStore:
    """Stockage en mémoire, persisté sur disque (embeddings .npy + documents .json)."""

    def __init__(self, persist_dir: Optional[str] = None, collection_name: str = "hcp_documents"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.texts: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.ids: List[str] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        self._bm25_ready = False
        if persist_dir:
            self.load()

    # ------------------------------------------------------------ persistance
    def _paths(self):
        base = os.path.join(self.persist_dir, self.collection_name)
        return base + "_embeddings.npy", base + "_documents.json"

    def load(self) -> bool:
        emb_path, doc_path = self._paths()
        if not (os.path.exists(emb_path) and os.path.exists(doc_path)):
            return False
        try:
            with open(doc_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.texts = data["texts"]
            self.metadatas = data["metadatas"]
            self.ids = data["ids"]
            self.embeddings = np.load(emb_path).astype(np.float32)
            self._bm25_ready = False
            logger.info(f"Index chargé: {len(self.texts)} documents")
            return True
        except Exception as e:
            logger.error(f"Index illisible ({e}), il sera reconstruit")
            self.clear(save=False)
            return False

    def save(self):
        if not self.persist_dir:
            return
        os.makedirs(self.persist_dir, exist_ok=True)
        emb_path, doc_path = self._paths()
        np.save(emb_path, self.embeddings.astype(np.float16))
        with open(doc_path, "w", encoding="utf-8") as f:
            json.dump({"texts": self.texts, "metadatas": self.metadatas, "ids": self.ids},
                      f, ensure_ascii=False)

    # ------------------------------------------------------------- écriture
    def add_documents(self, texts: List[str], embeddings, metadatas: List[Dict[str, Any]],
                      ids: Optional[List[str]] = None, save: bool = True):
        if not texts:
            return
        vectors = np.asarray(embeddings, dtype=np.float32)
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in texts]
        if self.embeddings.size == 0:
            self.embeddings = vectors
        else:
            if vectors.shape[1] != self.embeddings.shape[1]:
                raise ValueError("Dimension d'embedding différente de celle de l'index existant")
            self.embeddings = np.vstack([self.embeddings, vectors])
        self.texts.extend(texts)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)
        self._bm25_ready = False
        if save:
            self.save()
        logger.info(f"Ajouté {len(texts)} documents (total {len(self.texts)})")

    def clear(self, save: bool = True):
        self.texts, self.metadatas, self.ids = [], [], []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        self._bm25_ready = False
        if save:
            self.save()

    delete_collection = clear

    # ------------------------------------------------------------- lecture
    def count(self) -> int:
        return len(self.texts)

    def get_all(self) -> List[Dict[str, Any]]:
        return [
            {"id": self.ids[i], "text": self.texts[i], "metadata": self.metadatas[i]}
            for i in range(len(self.texts))
        ]

    # ---------------------------------------------------------------- BM25
    def _build_bm25(self):
        self._doc_tf = []
        df = Counter()
        lengths = []
        for text in self.texts:
            tf = Counter(tokenize(text))
            self._doc_tf.append(tf)
            df.update(tf.keys())
            lengths.append(sum(tf.values()))
        n = max(len(self.texts), 1)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._lengths = np.array(lengths, dtype=np.float32)
        self._avgdl = float(self._lengths.mean()) if lengths else 1.0
        self._postings = defaultdict(list)
        for i, tf in enumerate(self._doc_tf):
            for t, c in tf.items():
                self._postings[t].append((i, c))
        self._bm25_ready = True

    def _bm25_scores(self, query: str, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        if not self._bm25_ready:
            self._build_bm25()
        scores = np.zeros(len(self.texts), dtype=np.float32)
        for term in set(tokenize(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, c in self._postings[term]:
                denom = c + k1 * (1 - b + b * self._lengths[i] / self._avgdl)
                scores[i] += idf * c * (k1 + 1) / denom
        return scores

    # ------------------------------------------------------------ recherche
    def search(self, query_embedding, top_k: int = 5, query_text: Optional[str] = None,
               filter_metadata: Optional[Dict[str, Any]] = None,
               semantic_weight: float = 0.5,
               candidate_mask: Optional[np.ndarray] = None) -> List[Dict[str, Any]]:
        if not self.texts:
            return []
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        cosine = self.embeddings @ q
        scores = cosine.copy()
        if query_text:
            lexical = self._bm25_scores(query_text)
            if lexical.max() > 0:
                cos_n = (cosine - cosine.min()) / max(float(cosine.max() - cosine.min()), 1e-6)
                lex_n = lexical / lexical.max()
                scores = semantic_weight * cos_n + (1 - semantic_weight) * lex_n

        if candidate_mask is not None and candidate_mask.any():
            scores = np.where(candidate_mask, scores, -np.inf)

        if filter_metadata:
            mask = np.array([
                all(m.get(k) == v for k, v in filter_metadata.items()) for m in self.metadatas
            ])
            scores = np.where(mask, scores, -np.inf)

        top_k = min(top_k, len(self.texts))
        best = np.argpartition(-scores, top_k - 1)[:top_k]
        best = best[np.argsort(-scores[best])]
        return [
            {
                "id": self.ids[i],
                "text": self.texts[i],
                "metadata": self.metadatas[i],
                "score": float(scores[i]),
                "distance": float(1 - cosine[i]),
            }
            for i in best
            if np.isfinite(scores[i])
        ]
