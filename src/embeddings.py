"""
Module de génération des embeddings via OpenAI.
"""

from langchain_openai import OpenAIEmbeddings

from config.settings import Settings


def get_embeddings(model: str = None) -> OpenAIEmbeddings:
    """
    Crée une instance d'embeddings OpenAI.

    Args:
        model: Nom du modèle d'embeddings à utiliser.

    Returns:
        Instance OpenAIEmbeddings configurée.
    """
    model = model or Settings.EMBEDDING_MODEL

    embeddings = OpenAIEmbeddings(
        model=model,
        openai_api_key=Settings.OPENAI_API_KEY,
    )

    return embeddings
