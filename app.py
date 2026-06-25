import streamlit as st
import os
from dotenv import load_dotenv
import logging
from src.config import Config
from src.rag_engine import RAGEngine
from src.data_loader import DataLoader
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore

# Charger les variables d'environnement
load_dotenv()

# Configuration de la page
st.set_page_config(
    page_title="Chatbot HCP - Souss-Massa",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1a5f7a;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .source-card {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        font-size: 0.9rem;
    }
    .stats-box {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialiser les composants
@st.cache_resource
def init_rag_engine():
    """Initialise le moteur RAG avec cache"""
    try:
        if not Config.GROQ_API_KEY:
            st.warning("⚠️ GROQ_API_KEY non définie. Veuillez configurer votre fichier .env")
            return None
        
        embedding_model = EmbeddingGenerator(model_name=Config.EMBEDDING_MODEL)
        vector_store = VectorStore(
            persist_dir=Config.CHROMA_PERSIST_DIR,
            collection_name=Config.COLLECTION_NAME
        )
        
        return RAGEngine(vector_store=vector_store, embedding_model=embedding_model)
    
    except Exception as e:
        st.error(f"Erreur lors de l'initialisation: {e}")
        return None

# Initialiser le moteur RAG
if 'rag_engine' not in st.session_state:
    st.session_state.rag_engine = init_rag_engine()

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'page' not in st.session_state:
    st.session_state.page = "Chat"

# Sidebar avec navigation
with st.sidebar:
    st.markdown("## 📊 Navigation")
    
    # Boutons de navigation
    if st.button("💬 Chat", use_container_width=True):
        st.session_state.page = "Chat"
        st.rerun()
    
    if st.button("⚙️ Administration", use_container_width=True):
        st.session_state.page = "Administration"
        st.rerun()
    
    st.markdown("---")
    
    # Affichage des infos dans la sidebar
    st.markdown("## 🔧 Configuration")
    
    if st.session_state.rag_engine:
        try:
            stats = st.session_state.rag_engine.get_stats()
            st.markdown("### 📊 Statistiques")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("📄 Documents", stats['total_documents'])
            with col2:
                st.metric("🔍 Top K", stats['top_k'])
            
            st.markdown("### 🤖 Modèles")
            st.info(f"**Embedding:** {stats['embedding_model']}\n\n**LLM:** {stats['llm_model']}")
            
        except Exception as e:
            st.error(f"Erreur: {e}")
    else:
        st.warning("⚠️ Moteur RAG non initialisé")
    
    st.markdown("---")
    
    if st.button("🔄 Réinitialiser la conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    if st.button("📥 Charger les données d'exemple", use_container_width=True):
        with st.spinner("Chargement des données..."):
            loader = DataLoader()
            loader.create_sample_data()
            st.success("✅ Données d'exemple créées!")
            st.info("📊 Allez dans Administration pour indexer")
    
    st.markdown("---")
    st.markdown("### ℹ️ À propos")
    st.markdown("""
    **Version:** 1.0.0  
    **Auteur:** MEKKAOUI Brahim  
    **Stage:** 1ère ACI-ICSD 2025-2026  
    **HCP:** Direction Régionale d'Agadir
    """)

# Page Chat
if st.session_state.page == "Chat":
    st.markdown('<div class="main-header">📊 Chatbot HCP - Souss-Massa</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Assistant conversationnel pour les publications statistiques du HCP</div>', unsafe_allow_html=True)
    
    # Afficher l'historique des messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            if "sources" in message and message["sources"]:
                with st.expander("📚 Voir les sources"):
                    for source in message["sources"][:5]:
                        source_text = source.get('filename', 'Inconnu')
                        if 'page' in source:
                            source_text += f" (page {source['page']})"
                        if 'year' in source:
                            source_text += f" - {source['year']}"
                        st.markdown(f"- {source_text}")
    
    # Zone de saisie
    if prompt := st.chat_input("Posez votre question sur les statistiques..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            if st.session_state.rag_engine:
                with st.spinner("🔍 Recherche dans les données..."):
                    try:
                        result = st.session_state.rag_engine.ask(prompt)
                        
                        if result and result.get('answer'):
                            st.markdown(result['answer'])
                            
                            if result.get('sources'):
                                with st.expander("📚 Sources utilisées"):
                                    for source in result['sources'][:5]:
                                        source_text = source.get('filename', 'Inconnu')
                                        if 'page' in source:
                                            source_text += f" (page {source['page']})"
                                        if 'year' in source:
                                            source_text += f" - {source['year']}"
                                        st.markdown(f"- {source_text}")
                            
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": result['answer'],
                                "sources": result.get('sources', [])
                            })
                        else:
                            st.error("Impossible de générer une réponse.")
                            
                    except Exception as e:
                        st.error(f"Erreur: {str(e)}")
            else:
                st.warning("⚠️ Le moteur RAG n'est pas disponible.")

# Page Administration
elif st.session_state.page == "Administration":
    import pandas as pd
    from src.data_loader import DataLoader
    from src.data_processor import DataProcessor
    from src.embeddings import EmbeddingGenerator
    from src.vector_store import VectorStore
    
    st.markdown("# ⚙️ Administration")
    
    st.info("""
    Gérez les données du chatbot : téléchargez des fichiers, indexez-les, et visualisez la base de connaissances.
    """)
    
    try:
        embedding_model = EmbeddingGenerator(model_name=Config.EMBEDDING_MODEL)
        vector_store = VectorStore(
            persist_dir=Config.CHROMA_PERSIST_DIR,
            collection_name=Config.COLLECTION_NAME
        )
    except Exception as e:
        st.error(f"Erreur d'initialisation: {e}")
        st.stop()
    
    tab1, tab2, tab3 = st.tabs(["📤 Upload", "📊 Visualisation", "🔄 Gestion"])
    
    with tab1:
        st.markdown("### 📤 Téléchargement de fichiers")
        
        uploaded_files = st.file_uploader(
            "Sélectionnez des fichiers (Excel ou PDF)",
            type=['xlsx', 'xls', 'pdf'],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            st.info(f"{len(uploaded_files)} fichier(s) sélectionné(s)")
            
            if st.button("📥 Traiter et indexer les fichiers"):
                with st.spinner("Traitement en cours..."):
                    loader = DataLoader("data/raw")
                    processor = DataProcessor()
                    
                    all_documents = []
                    
                    for uploaded_file in uploaded_files:
                        file_path = os.path.join("data/raw", uploaded_file.name)
                        with open(file_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        ext = os.path.splitext(uploaded_file.name)[1].lower()
                        if ext in ['.xlsx', '.xls']:
                            docs = loader.load_excel(file_path)
                        elif ext == '.pdf':
                            docs = loader.load_pdf(file_path)
                        else:
                            continue
                        
                        all_documents.extend(docs)
                    
                    processed_docs = processor.process_documents(all_documents)
                    
                    if processed_docs:
                        texts = [doc['text'] for doc in processed_docs]
                        metadatas = [doc['metadata'] for doc in processed_docs]
                        
                        embeddings = embedding_model.encode(texts)
                        
                        vector_store.add_documents(
                            texts=texts,
                            embeddings=embeddings.tolist(),
                            metadatas=metadatas
                        )
                        
                        st.success(f"✅ {len(processed_docs)} documents indexés avec succès!")
                    else:
                        st.warning("Aucun document à indexer.")
    
    with tab2:
        st.markdown("### 📊 Visualisation des données")
        total_docs = vector_store.count()
        st.metric("📄 Total documents indexés", total_docs)
        
        if total_docs > 0:
            docs = vector_store.get_all()
            if docs:
                df_data = []
                for doc in docs[:100]:
                    metadata = doc.get('metadata', {})
                    df_data.append({
                        'ID': doc['id'][:8],
                        'Texte': doc['text'][:100] + '...',
                        'Fichier': metadata.get('filename', 'N/A'),
                        'Type': metadata.get('type', 'N/A')
                    })
                df = pd.DataFrame(df_data)
                st.dataframe(df, use_container_width=True)
    
    with tab3:
        st.markdown("### 🔄 Gestion de la base")
        if st.button("🗑️ Réinitialiser la base", type="primary"):
            vector_store.delete_collection()
            st.success("✅ Base réinitialisée")
            st.rerun()

if __name__ == "__main__":
    pass
