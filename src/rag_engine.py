from typing import List, Dict, Any, Optional
import os
import logging
import httpx
import json
from src.config import Config
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)

class RAGEngine:
    def __init__(self, vector_store: Optional[VectorStore] = None, 
                 embedding_model: Optional[EmbeddingGenerator] = None):
        self.vector_store = vector_store or VectorStore(
            persist_dir=Config.CHROMA_PERSIST_DIR,
            collection_name=Config.COLLECTION_NAME
        )
        
        self.embedding_model = embedding_model or EmbeddingGenerator(
            model_name=Config.EMBEDDING_MODEL
        )
        
        self.top_k = Config.TOP_K
        self.temperature = Config.TEMPERATURE
        self.max_tokens = Config.MAX_TOKENS
        self.model = Config.DEFAULT_LLM_MODEL
        
        self.api_key = Config.GROQ_API_KEY
        self.base_url = "https://api.groq.com/openai/v1"
        self.client = None
        
        try:
            self.client = httpx.Client(
                base_url=self.base_url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                timeout=60.0
            )
            logger.info("Client HTTP Groq initialise avec succes")
        except Exception as e:
            logger.error(f"Erreur d initialisation du client: {e}")
            self.client = None
        
        self.system_prompt = """Tu es un assistant expert en donnees statistiques du Haut-Commissariat au Plan (HCP) du Maroc.
Tu reponds aux questions sur les indicateurs economiques, demographiques et sociaux de la region Souss-Massa.

REGLES IMPORTANTES:
1. Utilise UNIQUEMENT les informations fournies dans le contexte ci-dessous
2. Si l information n est pas dans le contexte, dis clairement: Je ne trouve pas cette information dans les donnees disponibles
3. Cite les sources (fichier, annee, province) dans ta reponse
4. Reponds en francais de maniere claire et professionnelle
5. Pour les donnees numeriques, donne des chiffres precis avec leur unite

CONTEXTE:
{context}

QUESTION: {question}

REPONSE:"""
    
    def ask(self, question: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        try:
            if not self.client:
                return {
                    'answer': "Le client Groq n est pas disponible. Verifiez votre installation.",
                    'sources': [],
                    'context': None
                }
            
            question_embedding = self.embedding_model.encode(question)
            k = top_k or self.top_k
            results = self.vector_store.search(
                query_embedding=question_embedding.tolist(),
                top_k=k
            )
            
            context = self._build_context(results)
            sources = [r.get('metadata', {}) for r in results]
            
            if not results:
                return {
                    'answer': "Je n ai pas trouve d informations pertinentes dans la base de connaissances pour repondre a votre question.",
                    'sources': [],
                    'context': None
                }
            
            full_prompt = self.system_prompt.format(
                context=context,
                question=question
            )
            
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Tu es un assistant expert en statistiques."},
                    {"role": "user", "content": full_prompt}
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens
            }
            
            response = self.client.post(
                f"{self.base_url}/chat/completions",
                json=payload
            )
            
            if response.status_code == 200:
                data = response.json()
                answer = data.get('choices', [{}])[0].get('message', {}).get('content', '')
            else:
                answer = f"Erreur API Groq: {response.status_code} - {response.text}"
            
            return {
                'answer': answer,
                'sources': sources,
                'context': context,
                'model': self.model
            }
            
        except Exception as e:
            logger.error(f"Erreur dans RAGEngine.ask: {e}")
            return {
                'answer': f"Une erreur est survenue: {str(e)}",
                'sources': [],
                'context': None
            }
    
    def _build_context(self, results: List[Dict[str, Any]]) -> str:
        if not results:
            return "Aucune information disponible."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            text = result.get('text', '')
            metadata = result.get('metadata', {})
            
            source_info = []
            if 'filename' in metadata:
                source_info.append(f"fichier: {metadata['filename']}")
            if 'year' in metadata:
                source_info.append(f"annee: {metadata['year']}")
            if 'province' in metadata:
                source_info.append(f"province: {metadata['province']}")
            
            source_str = ", ".join(source_info) if source_info else "source non specifiee"
            context_parts.append(f"Document {i} ({source_str}):\n{text}")
        
        return "\n\n".join(context_parts)
    
    def add_documents(self, texts: List[str], metadatas: List[Dict[str, Any]]):
        embeddings = self.embedding_model.encode(texts)
        self.vector_store.add_documents(
            texts=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )
        logger.info(f"Ajoute {len(texts)} documents a la base de connaissances")
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            'total_documents': self.vector_store.count(),
            'embedding_model': Config.EMBEDDING_MODEL,
            'llm_model': self.model,
            'top_k': self.top_k
        }
