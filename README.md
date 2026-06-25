# 📊 Chatbot HCP – Assistant Statistique pour la Région Souss-Massa

[![Streamlit](https://img.shields.io/badge/Streamlit-1.28.0-FF4B4B.svg?style=flat\&logo=streamlit)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat\&logo=python)](https://www.python.org)
[![Groq](https://img.shields.io/badge/Groq-API-FF6B00.svg?style=flat)](https://console.groq.com)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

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
* [Licence](#-licence)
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
git clone https://github.com/<username>/hcp-chatbot.git
cd hcp-chatbot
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
EMBEDDING_MODEL=all-MiniLM-L6-v2
DEFAULT_LLM_MODEL=llama3-70b-8192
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
| all-MiniLM-L6-v2                      | 384        | ✅           |
| paraphrase-multilingual-MiniLM-L12-v2 | 384        | ✅✅          |
| multilingual-e5-small                 | 384        | ✅✅✅         |

### Modèles LLM disponibles via Groq

| Modèle       | ID                 |
| ------------ | ------------------ |
| Llama 3 70B  | llama3-70b-8192    |
| Llama 3 8B   | llama3-8b-8192     |
| Mixtral 8x7B | mixtral-8x7b-32768 |
| Gemma 2 9B   | gemma2-9b-it       |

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

## 📝 Licence

Distribué sous licence MIT.

---

## 👨‍💻 Auteur

**Brahim Mekkaoui**

* Étudiant en Ingénierie des Systèmes d'Information
* École des Sciences de l'Information (ESI)
* Stage HCP Agadir – Juillet 2025

---



<div align="center">

### 📊 Projet réalisé dans le cadre du stage au HCP Agadir

Développement d'un assistant intelligent de consultation des données statistiques régionales.

</div>
