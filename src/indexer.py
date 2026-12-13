"""
Construction et mise à jour de l'index à partir des fichiers de data/raw.

L'index est enregistré dans data/index avec un manifeste (empreinte des
fichiers + modèle d'embeddings). S'il est à jour, il est simplement rechargé :
au démarrage sur Streamlit Cloud, aucun calcul d'embeddings n'est nécessaire.
"""

import hashlib
import json
import logging
import os
from typing import Callable, Dict, List, Optional

from src.data_loader import DataLoader
from src.data_processor import DataProcessor
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)

INDEX_VERSION = 2  # à incrémenter si le format des documents change
MANIFEST = "manifest.json"


def _file_digest(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compute_manifest(loader: DataLoader, model_name: str, region: Optional[str]) -> Dict:
    return {
        "version": INDEX_VERSION,
        "embedding_model": model_name,
        "region": region,
        "files": {os.path.basename(p): _file_digest(p) for p in loader.list_files()},
    }


def read_manifest(index_dir: str) -> Optional[Dict]:
    path = os.path.join(index_dir, MANIFEST)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def write_manifest(index_dir: str, manifest: Dict):
    os.makedirs(index_dir, exist_ok=True)
    with open(os.path.join(index_dir, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def index_documents(documents: List[Dict], store: VectorStore, embedder: EmbeddingGenerator,
                    progress: Optional[Callable[[float], None]] = None, batch_size: int = 256,
                    save: bool = True) -> int:
    processed = DataProcessor().process_documents(documents)
    total = len(processed)
    for start in range(0, total, batch_size):
        batch = processed[start:start + batch_size]
        texts = [d["text"] for d in batch]
        store.add_documents(texts, embedder.encode(texts), [d["metadata"] for d in batch], save=False)
        if progress:
            progress(min(1.0, (start + len(batch)) / max(total, 1)))
    if save:
        store.save()
    return total


def load_or_build_index(data_dir: str, index_dir: str, embedder: EmbeddingGenerator,
                        region: Optional[str], force: bool = False,
                        progress: Optional[Callable[[float], None]] = None) -> VectorStore:
    loader = DataLoader(data_dir, region=region)
    expected = compute_manifest(loader, embedder.model_name, region)
    store = VectorStore(persist_dir=index_dir)

    if not force and store.count() > 0 and read_manifest(index_dir) == expected:
        logger.info("Index à jour, rechargé depuis le disque")
        return store

    logger.info("Construction de l'index...")
    store.clear(save=False)
    count = index_documents(loader.load_all(), store, embedder, progress=progress)
    write_manifest(index_dir, expected)
    logger.info(f"Index construit: {count} documents")
    return store
