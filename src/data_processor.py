from typing import List, Dict, Any
import pandas as pd
import re
from src.utils import chunk_text, clean_text

class DataProcessor:
    """Processeur de données pour le chatbot"""
    
    def __init__(self):
        self.chunk_size = 500
        self.overlap = 50
    
    def process_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Traite les documents pour la recherche vectorielle
        
        Args:
            documents: Liste de documents bruts
            
        Returns:
            Liste de documents traités
        """
        processed = []
        
        for doc in documents:
            text = clean_text(doc['text'])
            metadata = doc.get('metadata', {})
            
            # Si le texte est long, le diviser en chunks
            if len(text.split()) > self.chunk_size:
                chunks = chunk_text(text, self.chunk_size, self.overlap)
                
                for i, chunk in enumerate(chunks):
                    chunk_metadata = metadata.copy()
                    chunk_metadata['chunk'] = i
                    chunk_metadata['total_chunks'] = len(chunks)
                    
                    processed.append({
                        'text': chunk,
                        'metadata': chunk_metadata
                    })
            else:
                processed.append({
                    'text': text,
                    'metadata': metadata
                })
        
        return processed
    
    def extract_keywords(self, text: str) -> List[str]:
        """
        Extrait les mots-clés d'un texte
        
        Args:
            text: Texte à analyser
            
        Returns:
            Liste des mots-clés
        """
        # Nettoyer et tokeniser
        words = re.findall(r'\b[a-zA-ZÀ-ÿ]{3,}\b', text.lower())
        
        # Stop words (version simplifiée)
        stop_words = {'le', 'la', 'les', 'de', 'des', 'un', 'une', 'et', 'ou', 
                     'pour', 'par', 'sur', 'dans', 'avec', 'sans', 'plus',
                     'très', 'taux', 'année', 'region', 'données'}
        
        # Filtrer les stop words
        keywords = [w for w in words if w not in stop_words]
        
        # Compter les occurrences
        from collections import Counter
        counts = Counter(keywords)
        
        # Retourner les 10 plus fréquents
        return [word for word, _ in counts.most_common(10)]
    
    def add_citations(self, response: str, sources: List[Dict[str, Any]]) -> str:
        """
        Ajoute des citations à la réponse
        
        Args:
            response: Réponse du chatbot
            sources: Sources utilisées
            
        Returns:
            Réponse avec citations
        """
        if not sources:
            return response
        
        citations = []
        for i, source in enumerate(sources[:3], 1):
            filename = source.get('filename', 'Document')
            page = source.get('page', '')
            
            if page:
                citations.append(f"[{i}] {filename}, page {page}")
            else:
                citations.append(f"[{i}] {filename}")
        
        return f"{response}\n\n**Sources:**\n" + "\n".join(citations)