"""
Module de découpage du texte en chunks pour l'indexation vectorielle.
"""

from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config.settings import Settings


def split_documents(
    documents: List[Document],
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """
    Découpe les documents en chunks de taille optimale pour le RAG.

    Args:
        documents: Liste de Documents LangChain à découper.
        chunk_size: Taille maximale de chaque chunk (en caractères).
        chunk_overlap: Chevauchement entre chunks consécutifs.

    Returns:
        Liste de Documents découpés en chunks.
    """
    chunk_size = chunk_size or Settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or Settings.CHUNK_OVERLAP

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)
    return chunks
