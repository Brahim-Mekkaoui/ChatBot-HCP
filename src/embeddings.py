"""
Génération d'embeddings avec FastEmbed (ONNX, sans PyTorch) :
léger, rapide sur CPU et compatible avec Streamlit Community Cloud.
"""

import logging
from typing import List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# Les anciens noms courts du README restent acceptés
_ALIASES = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
    "paraphrase-multilingual-MiniLM-L12-v2": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}


class EmbeddingGenerator:
    """Générateur d'embeddings normalisés pour les textes"""

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                 cache_dir: Optional[str] = None):
        from fastembed import TextEmbedding

        self.model_name = _ALIASES.get(model_name, model_name)
        logger.info(f"Chargement du modèle d'embeddings: {self.model_name}")
        self.model = TextEmbedding(model_name=self.model_name, cache_dir=cache_dir)
        self.dimension = int(self.encode("test").shape[1])
        logger.info(f"Modèle chargé, dimension: {self.dimension}")

    def encode(self, texts: Union[str, List[str]], batch_size: int = 64) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        vectors = np.array(list(self.model.embed(texts, batch_size=batch_size)), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms
