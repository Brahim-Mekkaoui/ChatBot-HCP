import streamlit as st
import os
import pandas as pd
from src.data_loader import DataLoader
from src.data_processor import DataProcessor
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.config import Config

st.set_page_config(page_title="Administration", page_icon="⚙️")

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

with tab3:
    st.markdown("### 🔄 Gestion de la base")
    if st.button("🗑️ Réinitialiser la base", type="primary"):
        vector_store.delete_collection()
        st.success("✅ Base réinitialisée")
        st.rerun()
