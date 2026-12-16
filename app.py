import os

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Chatbot HCP - Souss-Massa",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.config import Config  # noqa: E402  (après set_page_config)
from src.data_loader import SUPPORTED_EXTENSIONS, DataLoader  # noqa: E402
from src.embeddings import EmbeddingGenerator  # noqa: E402
from src.indexer import index_documents, load_or_build_index  # noqa: E402
from src.rag_engine import RAGEngine  # noqa: E402

st.markdown("""
    <style>
    .main-header { font-size: 2.3rem; color: #1a5f7a; text-align: center; margin-bottom: 0.3rem; }
    .sub-header { font-size: 1rem; color: #666; text-align: center; margin-bottom: 1.5rem; }
    </style>
""", unsafe_allow_html=True)

# À incrémenter quand le code du moteur change (sinon Streamlit garde l'ancien en cache)
ENGINE_VERSION = "3"

EXAMPLES = [
    "Quelle est la population légale de la région Souss-Massa ?",
    "Quel est le taux de chômage dans la province de Tiznit ?",
    "Compare le taux d'analphabétisme des 10 ans et plus entre Taroudant et Tata.",
    "Quelle est la taille moyenne des ménages dans la commune d'Agadir ?",
]


# ---------------------------------------------------------------- ressources
@st.cache_resource(show_spinner="Chargement du modèle d'embeddings...")
def get_embedder() -> EmbeddingGenerator:
    return EmbeddingGenerator(Config.EMBEDDING_MODEL, cache_dir=Config.MODEL_CACHE_DIR)


@st.cache_resource(show_spinner="Chargement de la base de connaissances...")
def get_store(version: str = ENGINE_VERSION):
    return load_or_build_index(Config.DATA_DIR, Config.INDEX_DIR, get_embedder(), Config.REGION)


@st.cache_resource
def get_engine(version: str = ENGINE_VERSION) -> RAGEngine:
    # La version force la création d'un nouveau moteur après une mise à jour du code
    return RAGEngine(vector_store=get_store(version), embedding_model=get_embedder())


def format_source(source: dict) -> str:
    text = source.get("filename", "Inconnu")
    if source.get("territoire"):
        text = f"{source['territoire']} — {text}"
    if source.get("sheet"):
        text += f" (feuille {source['sheet']})"
    if source.get("page"):
        text += f" (page {source['page']})"
    return text


def show_sources(sources):
    if not sources:
        return
    with st.expander("📚 Sources utilisées"):
        seen = []
        for s in sources:
            label = format_source(s)
            if label not in seen:
                seen.append(label)
        for label in seen:
            st.markdown(f"- {label}")


try:
    engine = get_engine(ENGINE_VERSION)
    init_error = None
except Exception as e:  # le modèle ou l'index n'a pas pu être chargé
    engine, init_error = None, e

if "messages" not in st.session_state:
    st.session_state.messages = []
if "page" not in st.session_state:
    st.session_state.page = "Chat"

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 📊 Navigation")
    if st.button("💬 Chat", use_container_width=True):
        st.session_state.page = "Chat"
        st.rerun()
    if st.button("⚙️ Administration", use_container_width=True):
        st.session_state.page = "Administration"
        st.rerun()

    st.markdown("---")
    st.markdown("## 🔧 Configuration")
    if engine:
        stats = engine.get_stats()
        col1, col2 = st.columns(2)
        col1.metric("📄 Extraits", f"{stats['total_documents']:,}".replace(",", " "))
        col2.metric("🔍 Top K", stats["top_k"])
        st.info(f"**Embedding :** {stats['embedding_model'].split('/')[-1]}\n\n**LLM :** {stats['llm_model']}")
        if not Config.GROQ_API_KEY:
            st.error("GROQ_API_KEY manquante : ajoutez-la dans `.env` (local) ou dans les Secrets Streamlit.")
    else:
        st.error(f"Initialisation impossible : {init_error}")

    st.markdown("---")
    if st.button("🔄 Réinitialiser la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### ℹ️ À propos")
    st.markdown("""
    **Version :** 1.1.0
    **Auteur :** MEKKAOUI Brahim
    **Stage :** 1ère ACI-ICSD 2025-2026
    **HCP :** Direction Régionale d'Agadir
    """)

# --------------------------------------------------------------------- Chat
if st.session_state.page == "Chat":
    st.markdown('<div class="main-header">📊 Chatbot HCP - Souss-Massa</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">{Config.APP_DESCRIPTION}</div>', unsafe_allow_html=True)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            show_sources(message.get("sources"))

    prompt = st.chat_input("Posez votre question sur les statistiques...") or st.session_state.pop("pending", None)

    if not st.session_state.messages and not prompt:
        st.markdown("**Exemples de questions :**")
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            if cols[i % 2].button(example, key=f"ex{i}", use_container_width=True):
                st.session_state.pending = example
                st.rerun()

    if prompt:
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if engine is None:
                st.warning("⚠️ Le moteur RAG n'est pas disponible.")
            else:
                with st.spinner("🔍 Recherche dans les données..."):
                    result = engine.ask(prompt, history=history)
                st.markdown(result["answer"])
                show_sources(result.get("sources"))
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result.get("sources", []),
                })

# ----------------------------------------------------------- Administration
elif st.session_state.page == "Administration":
    st.markdown("# ⚙️ Administration")
    st.info("Ajoutez des fichiers (Excel ou PDF), indexez-les et consultez la base de connaissances.")

    if engine is None:
        st.error(f"Initialisation impossible : {init_error}")
        st.stop()

    store = engine.vector_store
    embedder = engine.embedding_model
    tab1, tab2, tab3 = st.tabs(["📤 Upload", "📊 Visualisation", "🔄 Gestion"])

    with tab1:
        st.markdown("### 📤 Téléchargement de fichiers")
        st.caption(
            "Sur Streamlit Cloud, les fichiers ajoutés ici sont perdus au redémarrage de l'application. "
            "Pour les garder, ajoutez-les au dossier data/raw du dépôt GitHub."
        )
        uploaded_files = st.file_uploader(
            "Sélectionnez des fichiers (Excel ou PDF)",
            type=[e.strip(".") for e in SUPPORTED_EXTENSIONS],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("📥 Traiter et indexer les fichiers"):
            loader = DataLoader(Config.DATA_DIR, region=Config.REGION)
            all_documents = []
            for uploaded in uploaded_files:
                path = os.path.join(Config.DATA_DIR, os.path.basename(uploaded.name))
                with open(path, "wb") as f:
                    f.write(uploaded.getbuffer())
                all_documents.extend(loader.load_file(path))
            if all_documents:
                bar = st.progress(0.0, text="Calcul des embeddings...")
                count = index_documents(all_documents, store, embedder,
                                        progress=lambda p: bar.progress(p, text="Calcul des embeddings..."))
                st.success(f"✅ {count} extraits indexés avec succès !")
            else:
                st.warning("Aucun contenu exploitable dans ces fichiers.")

    with tab2:
        st.markdown("### 📊 Visualisation des données")
        total = store.count()
        st.metric("📄 Total d'extraits indexés", total)
        if total:
            docs = store.get_all()
            files = sorted({d["metadata"].get("filename", "N/A") for d in docs})
            choice = st.selectbox("Fichier", files)
            rows = [
                {
                    "Territoire": d["metadata"].get("territoire", ""),
                    "Feuille": d["metadata"].get("sheet", d["metadata"].get("page", "")),
                    "Texte": d["text"][:200].replace("\n", " ") + "...",
                }
                for d in docs if d["metadata"].get("filename") == choice
            ]
            st.dataframe(pd.DataFrame(rows[:500]), use_container_width=True)

    with tab3:
        st.markdown("### 🔄 Gestion de la base")
        st.write("Reconstruit l'index à partir de tous les fichiers présents dans data/raw.")
        if st.button("🔁 Reconstruire l'index", type="primary"):
            bar = st.progress(0.0, text="Reconstruction...")
            load_or_build_index(Config.DATA_DIR, Config.INDEX_DIR, embedder, Config.REGION, force=True,
                                progress=lambda p: bar.progress(p, text="Reconstruction..."))
            get_store.clear()
            get_engine.clear()
            st.success("✅ Index reconstruit")
            st.rerun()
