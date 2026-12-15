import os
from dotenv import load_dotenv
import logging

# Charger les variables d'environnement
load_dotenv()

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class Config:
    """Configuration de l'application"""
    
    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    
    # Modèles
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    DEFAULT_LLM_MODEL = os.getenv("DEFAULT_LLM_MODEL", "llama-3.3-70b-versatile")
    
    # ChromaDB
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    
    # Collection par défaut
    COLLECTION_NAME = "hcp_documents"
    
    # RAG Configuration
    TOP_K = 5
    TEMPERATURE = 0.3
    MAX_TOKENS = 500
    
    # Application
    APP_TITLE = os.getenv("APP_TITLE", "Chatbot HCP Souss-Massa")
    APP_DESCRIPTION = os.getenv("APP_DESCRIPTION", 
        "Assistant conversationnel pour les publications statistiques du HCP")
    
    @classmethod
    def validate(cls):
        """Valide la configuration"""
        if not cls.GROQ_API_KEY:
            logger.warning("GROQ_API_KEY non définie. Le chatbot ne pourra pas générer de réponses.")
            return False
        return True

# Valider la configuration au chargement
if not Config.validate():
    logger.error("Configuration invalide. Vérifiez votre fichier .env")