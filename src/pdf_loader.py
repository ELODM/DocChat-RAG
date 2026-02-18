"""
Module de chargement et extraction de texte depuis des fichiers PDF.
"""

import io
from typing import List

from PyPDF2 import PdfReader
from langchain.schema import Document


def load_pdfs(uploaded_files) -> List[Document]:
    """
    Charge et extrait le texte de fichiers PDF uploadés via Streamlit.

    Args:
        uploaded_files: Liste de fichiers uploadés (Streamlit UploadedFile).

    Returns:
        Liste de Documents LangChain contenant le texte extrait.
    """
    documents = []

    for uploaded_file in uploaded_files:
        pdf_bytes = uploaded_file.read()
        reader = PdfReader(io.BytesIO(pdf_bytes))

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": uploaded_file.name,
                        "page": page_num + 1,
                        "total_pages": len(reader.pages),
                    },
                )
                documents.append(doc)

    return documents


def load_pdf_from_path(file_path: str) -> List[Document]:
    """
    Charge et extrait le texte d'un fichier PDF depuis un chemin local.

    Args:
        file_path: Chemin vers le fichier PDF.

    Returns:
        Liste de Documents LangChain contenant le texte extrait.
    """
    documents = []
    reader = PdfReader(file_path)

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            doc = Document(
                page_content=text,
                metadata={
                    "source": file_path,
                    "page": page_num + 1,
                    "total_pages": len(reader.pages),
                },
            )
            documents.append(doc)

    return documents
