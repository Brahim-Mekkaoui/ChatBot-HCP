import hashlib
import json
from datetime import datetime
from typing import List, Dict, Any
import re

def generate_document_id(text: str, metadata: Dict[str, Any] = None) -> str:
    """
    Génère un ID unique pour un document
    
    Args:
        text: Texte du document
        metadata: Métadonnées du document
        
    Returns:
        ID unique
    """
    content = text
    if metadata:
        content += json.dumps(metadata, sort_keys=True)
    
    return hashlib.md5(content.encode('utf-8')).hexdigest()

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Divise un texte en chunks de taille définie
    
    Args:
        text: Texte à diviser
        chunk_size: Taille des chunks
        overlap: Chevauchement entre chunks
        
    Returns:
        Liste des chunks
    """
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    
    return chunks

def clean_text(text: str) -> str:
    """
    Nettoie un texte (supprime les caractères spéciaux, espaces multiples, etc.)
    
    Args:
        text: Texte à nettoyer
        
    Returns:
        Texte nettoyé
    """
    # Supprimer les caractères non imprimables (on garde les retours à la ligne)
    text = ''.join(char for char in text if char.isprintable() or char == '\n')

    # Supprimer les espaces multiples, ligne par ligne
    lines = [re.sub(r'\s+', ' ', line).strip() for line in text.split('\n')]
    return '\n'.join(line for line in lines if line)

def format_response(response: str, sources: List[Dict[str, Any]]) -> str:
    """
    Formate la réponse du chatbot avec les sources
    
    Args:
        response: Réponse du LLM
        sources: Sources utilisées
        
    Returns:
        Réponse formatée
    """
    formatted = response
    
    if sources:
        formatted += "\n\n---\n**Sources:**"
        for i, source in enumerate(sources[:3], 1):
            filename = source.get('filename', 'Inconnu')
            formatted += f"\n{i}. {filename}"
            if 'page' in source:
                formatted += f" (page {source['page']})"
    
    return formatted

def get_timestamp() -> str:
    """Retourne un timestamp formaté"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def parse_table_from_text(text: str) -> List[Dict[str, Any]]:
    """
    Extrait des tableaux d'un texte (version simplifiée)
    
    Args:
        text: Texte contenant potentiellement un tableau
        
    Returns:
        Liste des tableaux trouvés
    """
    # Cette fonction est un placeholder pour une extraction plus complexe
    tables = []
    lines = text.split('\n')
    
    for line in lines:
        if '|' in line:  # Détection simple de tableau
            cells = [cell.strip() for cell in line.split('|')]
            if len(cells) > 1:
                tables.append(cells)
    
    return tables