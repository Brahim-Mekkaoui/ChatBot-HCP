"""
Vector Store - Avec fallback vers la version simple si chromadb n'est pas disponible
"""

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
    print("✅ ChromaDB disponible")
except ImportError:
    CHROMADB_AVAILABLE = False
    print("⚠️ ChromaDB non disponible, utilisation de la version simple")
    from src.vector_store_simple import SimpleVectorStore

from typing import List, Dict, Any, Optional
import uuid
import logging

logger = logging.getLogger(__name__)

class VectorStore:
    """Store vectoriel avec fallback automatique"""
    
    def __init__(self, persist_dir: str = "./chroma_db", collection_name: str = "hcp_documents"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        
        if CHROMADB_AVAILABLE:
            try:
                self.client = chromadb.PersistentClient(
                    path=persist_dir,
                    settings=Settings(anonymized_telemetry=False)
                )
                
                self.collection = self.client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                self._is_chromadb = True
                logger.info(f"✅ ChromaDB initialisé: {collection_name}")
                
            except Exception as e:
                logger.warning(f"⚠️ Erreur ChromaDB: {e}, utilisation de la version simple")
                self._store = SimpleVectorStore(persist_dir, collection_name)
                self._is_chromadb = False
        else:
            self._store = SimpleVectorStore(persist_dir, collection_name)
            self._is_chromadb = False
    
    def add_documents(self, texts: List[str], embeddings: List[List[float]], 
                      metadatas: List[Dict[str, Any]], ids: Optional[List[str]] = None):
        if self._is_chromadb:
            if ids is None:
                ids = [str(uuid.uuid4()) for _ in range(len(texts))]
            try:
                self.collection.add(
                    embeddings=embeddings,
                    documents=texts,
                    metadatas=metadatas,
                    ids=ids
                )
                logger.info(f"✅ Ajouté {len(texts)} documents à ChromaDB")
            except Exception as e:
                logger.error(f"Erreur ChromaDB: {e}")
        else:
            self._store.add_documents(texts, embeddings, metadatas, ids)
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter_metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if self._is_chromadb:
            try:
                results = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    where=filter_metadata
                )
                formatted_results = []
                if results['ids'] and results['ids'][0]:
                    for i in range(len(results['ids'][0])):
                        formatted_results.append({
                            'id': results['ids'][0][i],
                            'text': results['documents'][0][i] if results['documents'] else "",
                            'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                            'distance': results['distances'][0][i] if results['distances'] else None
                        })
                return formatted_results
            except Exception as e:
                logger.error(f"Erreur recherche ChromaDB: {e}")
                return []
        else:
            return self._store.search(query_embedding, top_k, filter_metadata)
    
    def count(self) -> int:
        if self._is_chromadb:
            return self.collection.count()
        else:
            return self._store.count()
    
    def get_all(self) -> List[Dict[str, Any]]:
        if self._is_chromadb:
            try:
                results = self.collection.get()
                if not results['ids']:
                    return []
                docs = []
                for i in range(len(results['ids'])):
                    docs.append({
                        'id': results['ids'][i],
                        'text': results['documents'][i],
                        'metadata': results['metadatas'][i]
                    })
                return docs
            except Exception as e:
                logger.error(f"Erreur: {e}")
                return []
        else:
            return self._store.get_all()
    
    def delete_collection(self):
        if self._is_chromadb:
            try:
                self.client.delete_collection(self.collection_name)
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info(f"Collection {self.collection_name} réinitialisée")
            except Exception as e:
                logger.error(f"Erreur: {e}")
        else:
            self._store.delete_collection()