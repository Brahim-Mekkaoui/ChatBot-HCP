"""
Moteur RAG : recherche hybride dans l'index puis génération de la réponse avec l'API Groq.
"""

import difflib
import logging
import time
from typing import Any, Dict, List, Optional

import httpx

from src.config import Config
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore, tokenize

import numpy as np

# Mots qui désignent un type de territoire (et non son nom)
_UNIT_WORDS = {
    "commune": "commune", "communes": "commune",
    "province": "province", "provinces": "province",
    "prefecture": "préfecture", "prefectures": "préfecture",
    "cercle": "cercle", "cercles": "cercle",
    "region": "région", "regions": "région", "regional": "région",
    "arrondissement": "arrondissement", "national": "national", "maroc": "national",
}
_NAME_STOP = set(_UNIT_WORDS) | {"dont", "centre", "urbain", "ensemble", "territoire", "royaume"}

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Tu es l'assistant statistique de la Direction Régionale du Haut-Commissariat au Plan (HCP) d'Agadir.
Tu réponds aux questions sur les indicateurs démographiques, socio-économiques et d'habitat, en particulier pour la région Souss-Massa (Recensement Général de la Population et de l'Habitat, RGPH 2024).

RÈGLES :
1. Utilise UNIQUEMENT les informations des documents fournis dans le contexte.
2. Si l'information n'y figure pas, dis-le clairement : « Je ne trouve pas cette information dans les données disponibles. » N'invente jamais de chiffre.
3. Donne les chiffres exacts avec leur unité (%, habitants, ménages...) et précise le territoire, le milieu (ensemble, urbain, rural) et le sexe concernés.
4. Fais attention aux homonymes : « Commune d'Agadir », « Préfecture d'Agadir-Ida-Ou-Tanane » et « Cercle d'Agadir Banlieue » sont des territoires différents. Précise lequel tu utilises.
5. Termine par la source (fichier et feuille), par exemple : « Source : HCP, RGPH 2024 ».
6. Réponds en français (ou dans la langue de la question), de manière claire et concise. Utilise un tableau Markdown pour les comparaisons."""


class RAGEngine:
    def __init__(self, vector_store: VectorStore, embedding_model: EmbeddingGenerator,
                 api_key: Optional[str] = None, model: Optional[str] = None):
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.top_k = Config.TOP_K
        self.temperature = Config.TEMPERATURE
        self.max_tokens = Config.MAX_TOKENS
        self.model = model or Config.DEFAULT_LLM_MODEL
        self.api_key = api_key if api_key is not None else Config.GROQ_API_KEY
        self.client = httpx.Client(
            base_url=Config.GROQ_BASE_URL,
            headers={"Authorization": f"Bearer {self.api_key or ''}"},
            timeout=90.0,
        )

    # ----------------------------------------------------------- territoires
    def _territory_index(self):
        if getattr(self, "_territories_for", None) is self.vector_store and \
                getattr(self, "_territories_count", -1) == self.vector_store.count():
            return self._territories
        names = {}
        for m in self.vector_store.metadatas:
            name = m.get("territoire")
            if name and name not in names:
                key = [t for t in tokenize(name) if t not in _NAME_STOP]
                if m.get("niveau") == "national":
                    key = ["national"]
                if key:
                    names[name] = (set(key), m.get("niveau", ""))
        self._territories = names
        self._territories_for = self.vector_store
        self._territories_count = self.vector_store.count()
        return names

    def _match_territories(self, query: str) -> List[str]:
        """Territoires dont tout le nom figure dans la question (ex. « Tiznit », « Agadir »)."""
        tokens = set(tokenize(query))
        if tokens & {"maroc", "marocain", "marocaine", "royaume", "pays"}:
            tokens.add("national")
        index = self._territory_index()

        def has(word: str) -> bool:
            # Tolère les variantes d'orthographe (Taroudant / Taroudannt, Inzegane / Inezgane)
            if word in tokens:
                return True
            return len(word) >= 5 and any(
                len(t) >= 5 and difflib.SequenceMatcher(None, word, t).ratio() >= 0.85 for t in tokens
            )

        matched = {name: lvl for name, (key, lvl) in index.items() if all(has(w) for w in key)}
        if not matched:  # nom composé cité en partie (« Chtouka », « Ida Ou Tanane »)
            matched = {name: lvl for name, (key, lvl) in index.items()
                       if any(has(w) for w in key if len(w) >= 5)}
        # Garder les noms les plus précis (« Agadir Ida Ou Tanane » plutôt que « Agadir »)
        specific = {
            n: lvl for n, lvl in matched.items()
            if not any(self._territories[n][0] < self._territories[o][0] for o in matched)
        }
        wanted = {lvl for w, lvl in _UNIT_WORDS.items() if w in tokens}
        typed = [n for n, lvl in specific.items() if lvl in wanted]
        if typed:
            return typed
        if wanted:  # type demandé mais nom moins précis : on garde aussi les noms plus courts
            typed = [n for n, lvl in matched.items() if lvl in wanted]
            if typed:
                return typed
        # Sans type précisé : pour un même nom, garder le niveau le plus large (province avant commune)
        rank = {"région": 0, "préfecture": 1, "province": 1, "commune": 2, "cercle": 3,
                "arrondissement": 4, "centre urbain": 5}
        best = {}
        for n, lvl in specific.items():
            key = frozenset(self._territories[n][0])
            if key not in best or rank.get(lvl, 9) < rank.get(specific[best[key]], 9):
                best[key] = n
        return list(best.values())

    # ---------------------------------------------------------------- search
    def retrieve(self, question: str, history: Optional[List[Dict[str, str]]] = None,
                 top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        query = question
        # Pour une question de relance courte (« et pour Tiznit ? »), on garde le sujet précédent
        if history and len(question.split()) <= 6:
            previous = [m["content"] for m in history if m["role"] == "user"]
            if previous:
                query = f"{previous[-1]} {question}"
        embedding = self.embedding_model.encode(query)[0]
        k = top_k or self.top_k

        # Le territoire cité dans la question courante l'emporte sur celui de la question précédente
        territories = self._match_territories(question) or self._match_territories(query)
        if not territories:
            return self.vector_store.search(embedding, top_k=k, query_text=query)

        # Recherche restreinte aux territoires cités, en privilégiant le milieu « Ensemble »
        # sauf si la question parle d'urbain ou de rural
        tokens = set(tokenize(query))
        wanted = set(territories)
        milieu_words = tokens & {"urbain", "urbaine", "urbains", "rural", "rurale", "ruraux", "ville", "campagne"}
        metas = self.vector_store.metadatas
        mask = np.array([m.get("territoire") in wanted for m in metas])
        if not milieu_words:
            ensemble = np.array([m.get("sheet") in ("Population", "Ménages") for m in metas])
            if (mask & ensemble).any():
                mask &= ensemble
        # Le nom du territoire n'aide plus à classer : on cherche sur l'indicateur
        name_tokens = set().union(*(self._territories[t][0] for t in territories))
        topic = " ".join(
            t for t in tokenize(query)
            if t not in _UNIT_WORDS and not any(
                t == n or difflib.SequenceMatcher(None, t, n).ratio() >= 0.85 for n in name_tokens)
        )
        per_territory = max(3, k // len(territories))
        results = self.vector_store.search(
            embedding, top_k=min(per_territory * len(territories), 4 * k),
            query_text=topic or query, candidate_mask=mask,
        )
        if len(territories) > 1:  # garantir chaque territoire cité (comparaisons)
            picked = []
            for t in territories:
                picked += [r for r in results if r["metadata"].get("territoire") == t][:per_territory]
            results = picked
        # Ajouter les définitions utiles
        extra = self.vector_store.search(embedding, top_k=2, query_text=query,
                                         filter_metadata={"type": "excel_texte"})
        return results + extra

    @staticmethod
    def _build_context(results: List[Dict[str, Any]]) -> str:
        parts = []
        for i, r in enumerate(results, 1):
            meta = r.get("metadata", {})
            src = meta.get("filename", "source inconnue")
            if meta.get("sheet"):
                src += f", feuille {meta['sheet']}"
            if meta.get("page"):
                src += f", page {meta['page']}"
            parts.append(f"[Document {i} — {src}]\n{r['text']}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ LLM
    def _chat(self, messages: List[Dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
        }
        if self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
            payload["include_reasoning"] = False

        for attempt in range(3):
            response = self.client.post("/chat/completions", json=payload)
            if response.status_code == 429 and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            break
        if response.status_code == 401:
            raise RuntimeError("Clé API Groq invalide (401). Vérifiez GROQ_API_KEY.")
        if response.status_code != 200:
            raise RuntimeError(f"Erreur API Groq {response.status_code}: {response.text[:300]}")
        return response.json()["choices"][0]["message"].get("content", "").strip()

    def ask(self, question: str, history: Optional[List[Dict[str, str]]] = None,
            top_k: Optional[int] = None) -> Dict[str, Any]:
        if not self.api_key:
            return {"answer": "⚠️ La clé GROQ_API_KEY n'est pas configurée.", "sources": []}
        if self.vector_store.count() == 0:
            return {"answer": "La base de connaissances est vide. Indexez des fichiers depuis la page Administration.",
                    "sources": []}
        try:
            results = self.retrieve(question, history, top_k)
            context = self._build_context(results)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for m in (history or [])[-6:]:
                messages.append({"role": m["role"], "content": m["content"]})
            messages.append({
                "role": "user",
                "content": f"CONTEXTE :\n{context}\n\nQUESTION : {question}",
            })
            answer = self._chat(messages)
            if not answer:
                answer = "Je n'ai pas pu générer de réponse. Reformulez la question."
            return {
                "answer": answer,
                "sources": [r["metadata"] for r in results],
                "context": context,
                "model": self.model,
            }
        except Exception as e:
            logger.error(f"Erreur dans RAGEngine.ask: {e}")
            return {"answer": f"Une erreur est survenue : {e}", "sources": []}

    def get_stats(self) -> Dict[str, Any]:
        return {
            "total_documents": self.vector_store.count(),
            "embedding_model": self.embedding_model.model_name,
            "llm_model": self.model,
            "top_k": self.top_k,
        }
