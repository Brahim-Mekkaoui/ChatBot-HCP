# 📊 Chatbot HCP – Assistant Statistique pour la Région Souss-Massa

[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg?style=flat\&logo=streamlit)](https://streamlit.io)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat\&logo=python)](https://www.python.org)
[![Groq](https://img.shields.io/badge/Groq-API-FF6B00.svg?style=flat)](https://console.groq.com)

**En bref :** assistant de questions-réponses (RAG) sur les publications et indicateurs du HCP pour la région Souss-Massa. Les documents Excel et PDF sont découpés, transformés en vecteurs (FastEmbed) et rangés dans un index local (recherche hybride cosinus + BM25) ; à chaque question, les passages les plus proches sont envoyés à un LLM (GPT-OSS 120B via Groq), qui répond en citant ces passages. Réalisé pendant mon stage au HCP Agadir (juillet 2025).

**In short (EN):** a retrieval-augmented chatbot over regional statistics published by Morocco's planning agency (HCP), built during a summer internship. Documents are chunked, embedded with a multilingual sentence-transformer, stored in a local hybrid (cosine + BM25) index, and the top passages are passed to GPT-OSS 120B on Groq.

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
│  gpt-oss-120b│ MiniLM (ONNX)│
└──────────────┴──────────────┘
               │
               ▼
┌─────────────────────────────┐
│  Index hybride (NumPy)      │
│  cosinus + BM25             │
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

| Technologie | Usage |
| ----------- | ----- |
| Python 3.11 – 3.14 | Langage |
| Streamlit 1.40+ | Interface web |
| Groq API (`openai/gpt-oss-120b`) | Génération des réponses |
| FastEmbed (ONNX, `all-MiniLM-L6-v2`) | Embeddings, sans PyTorch |
| NumPy | Index vectoriel + recherche lexicale BM25 |

### Data Processing

| Technologie | Usage                   |
| ----------- | ----------------------- |
| Pandas      | Lecture des tableaux du RGPH (en-têtes multi-lignes) |
| OpenPyXL    | Lecture Excel           |
| PDFPlumber  | Extraction PDF          |

----------- | ----------------------- |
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

Copier `.env.example` en `.env` puis renseigner la clé :

```env
GROQ_API_KEY=your_groq_api_key
DEFAULT_LLM_MODEL=openai/gpt-oss-120b
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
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

### Données et index

* Les fichiers de `data/raw` (Excel, PDF) sont lus automatiquement au démarrage.
* Pour le fichier RGPH 2024, l'application garde le total national, les totaux des 12 régions
  et tout le détail de la région Souss-Massa (préfectures, provinces, cercles, communes).
  La région se change avec la variable `REGION`.
* L'index est enregistré dans `data/index` (embeddings + manifeste). S'il correspond aux fichiers
  et au modèle, il est rechargé tel quel ; sinon il est reconstruit automatiquement.
  Après avoir ajouté un fichier dans `data/raw`, lancez l'application une fois en local puis
  commitez `data/index` pour éviter le calcul au démarrage sur Streamlit Cloud.

### Modèle d'embeddings

Par défaut : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (via FastEmbed), car les documents sont en français.

| Modèle                                | Dimensions | Multilingue |
| ------------------------------------- | ---------- | ----------- |
| all-MiniLM-L6-v2                      | 384        | ❌ (anglais) |
| paraphrase-multilingual-MiniLM-L12-v2 | 384        | ✅           |

Après un changement de modèle (variable `EMBEDDING_MODEL`), l'index de `data/index` est reconstruit automatiquement au démarrage ; recommitez-le ensuite.

### Modèles LLM (Groq)

Par défaut : `openai/gpt-oss-120b`. Les anciens modèles (`llama3-70b-8192`, `llama-3.3-70b-versatile`,
`mixtral`, `gemma`) ont été retirés par Groq et sont remplacés automatiquement.
Autres choix possibles : `openai/gpt-oss-20b` (plus rapide). Liste à jour : https://console.groq.com/docs/models

---

## 📖 Utilisation

### Étape 1 : Données

Les données du RGPH 2024 sont déjà indexées. Pour ajouter des fichiers :
**⚙️ Administration → 📤 Upload → 📥 Traiter et indexer les fichiers**.

### Étape 2 : Poser des questions

Utilisez la zone de chat ou les exemples proposés.


Exemples :

```text
Quel est le taux de chômage dans la commune d'Agadir ?
Donne-moi la population légale de la région Souss-Massa.
Compare le taux d'analphabétisme entre Taroudant et Tata.
Quelle est la taille moyenne des ménages ruraux à Tiznit ?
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
│   ├── raw/          # fichiers sources (Excel, PDF)
│   └── index/        # index pré-calculé (embeddings + textes)
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── data_processor.py
│   ├── embeddings.py
│   ├── indexer.py
│   ├── vector_store.py
│   ├── rag_engine.py
│   └── utils.py
│
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
│
├── tests/
└── docs/
```

---

## 🔧 Dépannage

### Erreur API Groq 404 (model not found)

Le modèle demandé a été retiré par Groq : mettez `DEFAULT_LLM_MODEL=openai/gpt-oss-120b`.

### Clé API absente

```text
GROQ_API_KEY non définie
```

Vérifiez votre fichier `.env` (local) ou les *Secrets* de l'application (Streamlit Cloud).

---

## ☁️ Déploiement sur Streamlit Community Cloud

1. Pousser le dépôt sur GitHub (le dossier `data/index` doit être commité).
2. Aller sur https://share.streamlit.io → **Create app** → **Deploy a public app from GitHub**.
3. Choisir le dépôt `Brahim-Mekkaoui/ChatBot-HCP`, la branche `main` et le fichier `app.py`.
4. Dans **Advanced settings** : Python 3.12 (recommandé) et, dans **Secrets** :

```toml
GROQ_API_KEY = "votre_cle_groq"
```

5. Cliquer sur **Deploy**. Le premier démarrage télécharge le modèle d'embeddings (~90 Mo).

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
