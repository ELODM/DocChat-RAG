"""Tests pour le module pdf_loader."""

import io
from unittest.mock import MagicMock, patch

from src.pdf_loader import load_pdfs


class TestLoadPdfs:
    """Tests pour la fonction load_pdfs."""

    @patch("src.pdf_loader.PdfReader")
    def test_load_single_pdf(self, mock_reader_class):
        """Test le chargement d'un PDF avec du texte."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Contenu de la page 1"

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]
        mock_reader_class.return_value = mock_reader

        uploaded_file = MagicMock()
        uploaded_file.name = "test.pdf"
        uploaded_file.read.return_value = b"fake pdf content"

        documents = load_pdfs([uploaded_file])

        assert len(documents) == 1
        assert documents[0].page_content == "Contenu de la page 1"
        assert documents[0].metadata["source"] == "test.pdf"
        assert documents[0].metadata["page"] == 1

    @patch("src.pdf_loader.PdfReader")
    def test_load_pdf_empty_pages_skipped(self, mock_reader_class):
        """Test que les pages vides sont ignorées."""
        mock_page_with_text = MagicMock()
        mock_page_with_text.extract_text.return_value = "Du texte"

        mock_page_empty = MagicMock()
        mock_page_empty.extract_text.return_value = ""

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page_empty, mock_page_with_text]
        mock_reader_class.return_value = mock_reader

        uploaded_file = MagicMock()
        uploaded_file.name = "test.pdf"
        uploaded_file.read.return_value = b"fake"

        documents = load_pdfs([uploaded_file])

        assert len(documents) == 1
        assert documents[0].metadata["page"] == 2

    def test_load_no_files(self):
        """Test avec une liste vide."""
        documents = load_pdfs([])
        assert documents == []

    @patch("src.pdf_loader.PdfReader")
    def test_load_multiple_pdfs(self, mock_reader_class):
        """Test le chargement de plusieurs PDFs."""
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Texte"

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]
        mock_reader_class.return_value = mock_reader

        files = []
        for name in ["doc1.pdf", "doc2.pdf"]:
            f = MagicMock()
            f.name = name
            f.read.return_value = b"fake"
            files.append(f)

        documents = load_pdfs(files)

        assert len(documents) == 2
        assert documents[0].metadata["source"] == "doc1.pdf"
        assert documents[1].metadata["source"] == "doc2.pdf"
