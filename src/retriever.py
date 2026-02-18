"""
Module de recherche sémantique dans le store vectoriel.
"""

from langchain_community.vectorstores import FAISS
from langchain.schema import BaseRetriever

from config.settings import Settings


def get_retriever(vector_store: FAISS, k: int = None) -> BaseRetriever:
    """
    Crée un retriever à partir du store vectoriel FAISS.

    Args:
        vector_store: Instance FAISS indexée.
        k: Nombre de documents pertinents à retourner.

    Returns:
        Retriever configuré pour la recherche sémantique.
    """
    k = k or Settings.RETRIEVER_K

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    return retriever
