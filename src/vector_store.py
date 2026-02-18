"""
Module de gestion du store vectoriel FAISS.
"""

import os
from typing import List

from langchain.schema import Document
from langchain_community.vectorstores import FAISS

from src.embeddings import get_embeddings
from config.settings import Settings


def create_vector_store(chunks: List[Document]) -> FAISS:
    """
    Crée un store vectoriel FAISS à partir de chunks de documents.

    Args:
        chunks: Liste de Documents découpés.

    Returns:
        Instance FAISS contenant les vecteurs indexés.
    """
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
    return vector_store


def save_vector_store(vector_store: FAISS, path: str = None):
    """
    Sauvegarde le store vectoriel sur le disque.

    Args:
        vector_store: Instance FAISS à sauvegarder.
        path: Chemin de sauvegarde.
    """
    path = path or Settings.VECTOR_STORE_PATH
    vector_store.save_local(path)


def load_vector_store(path: str = None) -> FAISS:
    """
    Charge un store vectoriel FAISS depuis le disque.

    Args:
        path: Chemin du store sauvegardé.

    Returns:
        Instance FAISS chargée, ou None si le fichier n'existe pas.
    """
    path = path or Settings.VECTOR_STORE_PATH

    if not os.path.exists(path):
        return None

    embeddings = get_embeddings()
    vector_store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    return vector_store
