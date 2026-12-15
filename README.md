# 📊 Chatbot HCP – Assistant Statistique pour la Région Souss-Massa

[![Streamlit](https://img.shields.io/badge/Streamlit-1.28.0-FF4B4B.svg?style=flat\&logo=streamlit)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat\&logo=python)](https://www.python.org)
[![Groq](https://img.shields.io/badge/Groq-API-FF6B00.svg?style=flat)](https://console.groq.com)

**En bref :** assistant de questions-réponses (RAG) sur les publications et indicateurs du HCP pour la région Souss-Massa. Les documents Excel et PDF sont découpés, transformés en vecteurs et rangés dans ChromaDB ; à chaque question, les passages les plus proches sont envoyés à un LLM (Llama 3.3 70B via Groq), qui répond en citant ces passages. Réalisé pendant mon stage au HCP Agadir (juillet 2025).

**In short (EN):** a retrieval-augmented chatbot over regional statistics published by Morocco's planning agency (HCP), built during a summer internship. Documents are chunked, embedded with a multilingual sentence-transformer, stored in ChromaDB, and the top passages are passed to Llama 3.3 70B on Groq.

---

## 📋 Table des matières

* [Présentation](#-présentation)
* [Fonctionnalités](#-fonctionnalités)
* [Architecture](#-architecture-technique)
* [Stack technologique](#-stack-technologique)
* [Installation](#-installation-rapide)
* [Configuration](#-configuration)
* [Utilisation](#-utilisation)
* [Structure du projet](#-structure-du-projet)
* [Dépannage](#-dépannage)
* [Déploiement Docker](#-déploiement-avec-docker)
* [Contribution](#-contribuer)
* [Auteur](#-auteur)

---

## 🎯 Présentation

**Chatbot HCP Souss-Massa** est un assistant conversationnel intelligent développé dans le cadre d’un stage à la Direction Régionale du Haut-Commissariat au Plan (HCP) d’Agadir.

L’application permet aux utilisateurs de consulter rapidement les publications, indicateurs et données statistiques de la région Souss-Massa grâce à une interface conversationnelle alimentée par l’intelligence artificielle et la recherche sémantique.

### Contexte du projet

* **Institution :** Haut-Commissariat au Plan (HCP) – Maroc
* **Direction :** Régionale d’Agadir
* **Service :** Documentation et Gestion de l’Information (SDGI)
* **Période du stage :** Juillet 2025

---

## ✨ Fonctionnalités

| Fonctionnalité                | Description                                     |
| ----------------------------- | ----------------------------------------------- |
| 💬 Chat conversationnel       | Interaction naturelle en français               |
| 🔍 Recherche sémantique       | Recherche basée sur les embeddings vectoriels   |
| 📊 Analyse de données         | Lecture et traitement de fichiers Excel et PDF  |
| 🤖 Génération augmentée (RAG) | Réponses contextualisées à partir des documents |
| 📁 Administration             | Upload, indexation et gestion documentaire      |
| 📈 Visualisation              | Consultation des statistiques et métadonnées    |

---

## 🏗️ Architecture technique

```text
┌─────────────────────────────┐
│      Interface Streamlit    │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│        Moteur RAG           │
├──────────────┬──────────────┤
│   Groq LLM   │ Embeddings   │
│  Llama 3     │ MiniLM       │
└──────────────┴──────────────┘
               │
               ▼
┌─────────────────────────────┐
│      Base Vectorielle       │
│ ChromaDB / Vector Store     │
└──────────────┬──────────────┘
               │
               ▼
┌─────────────────────────────┐
│      Excel / PDF            │
└─────────────────────────────┘
```

### Flux de traitement

1.  Chargement des documents
2.  Prétraitement et découpage des données
3.  Génération des embeddings
4.  Indexation dans la base vectorielle
5.  Recherche + génération de réponse (RAG)

---

## 🛠️ Stack technologique

### Backend

| Technologie           | Version |
| --------------------- | ------- |
| Python                | 3.10+   |
| Streamlit             | 1.28+   |
| Groq API              | Latest  |
| Sentence-Transformers | 2.3+    |
| ChromaDB              | 0.4+    |

### Data Processing

| Technologie | Usage                   |
| ----------- | ----------------------- |
| Pandas      | Manipulation de données |
| NumPy       | Calculs numériques      |
| OpenPyXL    | Lecture Excel           |
| PyPDF2      | Extraction PDF          |
| PDFPlumber  | Analyse PDF             |

---

## 🚀 Installation rapide

### Prérequis

* Python 3.10 ou supérieur
* Compte Groq
* Connexion Internet

### 1. Cloner le dépôt

```bash
git clone https://github.com/Brahim-Mekkaoui/ChatBot-HCP
cd ChatBot-HCP
```

### 2. Créer un environnement virtuel

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configurer l'application

Créer un fichier `.env` :

```env
GROQ_API_KEY=your_groq_api_key
CHROMA_PERSIST_DIR=./chroma_db
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
DEFAULT_LLM_MODEL=llama-3.3-70b-versatile
```

### 5. Lancer l'application

```bash
streamlit run app.py
```

Accès :

```text
http://localhost:8501
```

---

## ⚙️ Configuration

### Modèles d'embeddings recommandés

| Modèle                                | Dimensions | Multilingue |
| ------------------------------------- | ---------- | ----------- |
| all-MiniLM-L6-v2                      | 384        | ❌ (anglais) |
| paraphrase-multilingual-MiniLM-L12-v2 | 384        | ✅✅          |
| multilingual-e5-small                 | 384        | ✅✅✅         |

### Modèles LLM disponibles via Groq

| Modèle       | ID                 |
| ------------ | ------------------ |
| Llama 3.3 70B (par défaut) | llama-3.3-70b-versatile |
| Llama 3.1 8B (plus rapide) | llama-3.1-8b-instant    |

Les documents étant en français, le modèle d'embeddings par défaut est `paraphrase-multilingual-MiniLM-L12-v2` (`all-MiniLM-L6-v2` est entraîné sur de l'anglais). Après un changement de modèle d'embeddings, il faut vider la collection depuis la page Administration et réindexer les documents.

---

## 📖 Utilisation

### Étape 1 : Charger les données

Depuis la barre latérale :

```text
📥 Charger les données d'exemple
```

### Étape 2 : Indexer les documents

```text
⚙️ Administration
→ 📤 Upload
→ 📥 Traiter et indexer les fichiers
```

### Étape 3 : Poser des questions

Exemples :

```text
Quel est le taux de chômage à Agadir ?
Donne-moi la population de la région Souss-Massa.
Quels sont les indicateurs économiques récents ?
Compare le PIB des provinces.
```

---

## 📁 Structure du projet

```text
hcp-chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── Dockerfile
├── docker-compose.yml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── data_processor.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── rag_engine.py
│   └── utils.py
│
├── streamlit/
│   └── pages/
│
├── tests/
└── docs/
```

---

## 🔧 Dépannage

### Erreur ChromaDB

```text
ModuleNotFoundError: No module named 'chromadb'
```

Solution : l'application bascule automatiquement vers un stockage vectoriel simplifié.

### Clé API absente

```text
GROQ_API_KEY non définie
```

Vérifiez votre fichier `.env`.

### Performance lente

Utilisez le modèle :

```env
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

---

## 🐳 Déploiement avec Docker

### Construire l'image

```bash
docker build -t hcp-chatbot .
```

### Lancer le conteneur

```bash
docker-compose up -d
```

Application disponible sur :

```text
http://localhost:8501
```

---

## 🤝 Contribuer

1. Fork du projet
2. Créer une branche :

```bash
git checkout -b feature/ma-fonctionnalite
```

3. Commit :

```bash
git commit -m "Ajout d'une fonctionnalité"
```

4. Push :

```bash
git push origin feature/ma-fonctionnalite
```

5. Ouvrir une Pull Request

---

## ⚠️ Limites connues

* Pas encore de jeu de questions de référence : la qualité des réponses n'est pas mesurée par un score.
* Les réponses dépendent de la qualité de l'extraction des tableaux Excel et PDF.

---

## 👨‍💻 Auteur

**Brahim Mekkaoui**

* Étudiant en Ingénierie des Connaissances et Sciences de Données 
* École des Sciences de l'Information (ESI)

---



<div align="center">

### 📊 Projet réalisé dans le cadre du stage au HCP Agadir

Développement d'un assistant intelligent de consultation des données statistiques régionales.

</div>
