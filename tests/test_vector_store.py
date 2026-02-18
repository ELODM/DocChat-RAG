"""Tests pour le module vector_store."""

from unittest.mock import patch, MagicMock

from langchain.schema import Document

from src.vector_store import create_vector_store, save_vector_store, load_vector_store


class TestVectorStore:
    """Tests pour les fonctions du vector store."""

    @patch("src.vector_store.get_embeddings")
    @patch("src.vector_store.FAISS")
    def test_create_vector_store(self, mock_faiss, mock_embeddings):
        """Test la création d'un vector store."""
        mock_embeddings.return_value = MagicMock()
        mock_faiss.from_documents.return_value = MagicMock()

        chunks = [
            Document(page_content="Chunk 1", metadata={"source": "test.pdf"}),
            Document(page_content="Chunk 2", metadata={"source": "test.pdf"}),
        ]

        result = create_vector_store(chunks)

        mock_faiss.from_documents.assert_called_once()
        assert result is not None

    @patch("src.vector_store.FAISS")
    def test_save_vector_store(self, mock_faiss_class):
        """Test la sauvegarde du vector store."""
        mock_store = MagicMock()
        save_vector_store(mock_store, path="/tmp/test_index")
        mock_store.save_local.assert_called_once_with("/tmp/test_index")

    @patch("src.vector_store.os.path.exists", return_value=False)
    def test_load_vector_store_not_found(self, mock_exists):
        """Test le chargement quand le fichier n'existe pas."""
        result = load_vector_store(path="/tmp/nonexistent")
        assert result is None
