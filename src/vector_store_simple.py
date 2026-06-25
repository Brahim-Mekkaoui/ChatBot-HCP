"""
Version simplifiée de Vector Store - sans ChromaDB
Utilise une recherche basique en mémoire
"""

from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import json
import os

class SimpleVectorStore:
    """Vector store simple avec recherche par similarité cosinus"""
    
    def __init__(self, persist_dir: str = "./simple_db", collection_name: str = "documents"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.documents = []  # Liste des textes
        self.embeddings = []  # Liste des embeddings
        self.metadatas = []  # Liste des métadonnées
        self.ids = []  # Liste des IDs
        
        # Créer le dossier de persistance
        os.makedirs(persist_dir, exist_ok=True)
        
        # Charger les données persistantes si elles existent
        self._load_persistent()
    
    def _load_persistent(self):
        """Charge les données persistantes"""
        persist_file = os.path.join(self.persist_dir, f"{self.collection_name}.json")
        if os.path.exists(persist_file):
            try:
                with open(persist_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.documents = data.get('documents', [])
                    self.embeddings = data.get('embeddings', [])
                    self.metadatas = data.get('metadatas', [])
                    self.ids = data.get('ids', [])
            except Exception as e:
                print(f"Erreur de chargement: {e}")
    
    def _save_persistent(self):
        """Sauvegarde les données persistantes"""
        persist_file = os.path.join(self.persist_dir, f"{self.collection_name}.json")
        try:
            with open(persist_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'documents': self.documents,
                    'embeddings': self.embeddings,
                    'metadatas': self.metadatas,
                    'ids': self.ids
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Erreur de sauvegarde: {e}")
    
    def add_documents(self, texts: List[str], embeddings: List[List[float]], 
                      metadatas: List[Dict[str, Any]], ids: Optional[List[str]] = None):
        """Ajoute des documents"""
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(texts))]
        
        self.documents.extend(texts)
        self.embeddings.extend(embeddings)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)
        
        # Sauvegarder
        self._save_persistent()
        
        print(f"✅ Ajouté {len(texts)} documents")
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter_metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Recherche les documents les plus similaires"""
        if not self.embeddings:
            return []
        
        # Convertir en numpy
        query = np.array(query_embedding).reshape(1, -1)
        all_embeddings = np.array(self.embeddings)
        
        # Calculer les similarités cosinus
        similarities = cosine_similarity(query, all_embeddings)[0]
        
        # Obtenir les indices triés
        sorted_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Construire les résultats
        results = []
        for idx in sorted_indices:
            if similarities[idx] > 0.1:  # Seuil minimal de similarité
                results.append({
                    'id': self.ids[idx],
                    'text': self.documents[idx],
                    'metadata': self.metadatas[idx],
                    'distance': 1 - similarities[idx]  # Conversion en distance
                })
        
        return results
    
    def count(self) -> int:
        """Retourne le nombre de documents"""
        return len(self.documents)
    
    def get_all(self) -> List[Dict[str, Any]]:
        """Récupère tous les documents"""
        return [
            {'id': self.ids[i], 'text': self.documents[i], 'metadata': self.metadatas[i]}
            for i in range(len(self.documents))
        ]
    
    def delete_collection(self):
        """Supprime la collection"""
        self.documents = []
        self.embeddings = []
        self.metadatas = []
        self.ids = []
        self._save_persistent()