import os
import logging

from dotenv import load_dotenv

# Charger les variables d'environnement (.env en local)
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _get_setting(name: str, default=None):
    """Lit un paramètre depuis st.secrets (Streamlit Cloud) puis l'environnement (.env)."""
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        # Pas de secrets.toml ou Streamlit non lancé : on passe à l'environnement
        pass
    value = os.getenv(name)
    return value if value not in (None, "") else default


DEFAULT_LLM = "openai/gpt-oss-120b"

# Modèles Groq retirés : on les remplace automatiquement pour éviter une erreur 404
_RETIRED_LLM_PREFIXES = ("llama3-", "llama-3", "mixtral-", "gemma", "gemma2-", "deepseek-r1")


def _resolve_llm(model: str) -> str:
    if not model:
        return DEFAULT_LLM
    if model.lower().startswith(_RETIRED_LLM_PREFIXES):
        logger.warning("Modèle Groq '%s' retiré par Groq, remplacé par '%s'", model, DEFAULT_LLM)
        return DEFAULT_LLM
    return model


class Config:
    """Configuration de l'application"""

    # API
    GROQ_API_KEY = _get_setting("GROQ_API_KEY")
    GROQ_BASE_URL = "https://api.groq.com/openai/v1"

    # Modèles
    EMBEDDING_MODEL = _get_setting(
        "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    DEFAULT_LLM_MODEL = _resolve_llm(_get_setting("DEFAULT_LLM_MODEL", DEFAULT_LLM))

    # Données et index
    DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
    INDEX_DIR = os.path.join(PROJECT_ROOT, "data", "index")
    MODEL_CACHE_DIR = _get_setting("MODEL_CACHE_DIR", os.path.join(PROJECT_ROOT, ".model_cache"))

    # Région ciblée dans les fichiers RGPH (les totaux national et régionaux sont toujours gardés)
    REGION = _get_setting("REGION", "Souss-Massa")

    # RAG
    TOP_K = int(_get_setting("TOP_K", 8))
    TEMPERATURE = 0.2
    MAX_TOKENS = 2048

    # Application
    APP_TITLE = _get_setting("APP_TITLE", "Chatbot HCP Souss-Massa")
    APP_DESCRIPTION = _get_setting(
        "APP_DESCRIPTION", "Assistant conversationnel pour les publications statistiques du HCP"
    )

    @classmethod
    def validate(cls) -> bool:
        if not cls.GROQ_API_KEY:
            logger.warning("GROQ_API_KEY non définie. Le chatbot ne pourra pas générer de réponses.")
            return False
        return True
