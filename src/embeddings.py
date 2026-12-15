import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union
import logging

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Générateur d'embeddings pour les textes"""
    
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        """
        Initialise le modèle d'embeddings
        
        Args:
            model_name: Nom du modèle Sentence Transformers
        """
        logger.info(f"Chargement du modèle d'embeddings: {model_name}")
        
        try:
            self.model = SentenceTransformer(model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Modèle chargé, dimension: {self.dimension}")
        except Exception as e:
            logger.error(f"Erreur lors du chargement du modèle: {e}")
            raise
    
    def encode(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Encode les textes en embeddings
        
        Args:
            texts: Texte unique ou liste de textes
            
        Returns:
            Tableau numpy des embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Normalisation pour de meilleures performances
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        
        return embeddings
    
    def batch_encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode les textes par lots
        
        Args:
            texts: Liste de textes
            batch_size: Taille des lots
            
        Returns:
            Tableau numpy des embeddings
        """
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.encode(batch)
            all_embeddings.append(embeddings)
        
        return np.vstack(all_embeddings)