"""Tests pour le module text_splitter."""

from langchain.schema import Document

from src.text_splitter import split_documents


class TestSplitDocuments:
    """Tests pour la fonction split_documents."""

    def test_split_long_document(self):
        """Test le découpage d'un document long."""
        long_text = "Lorem ipsum. " * 200
        doc = Document(page_content=long_text, metadata={"source": "test.pdf", "page": 1})

        chunks = split_documents([doc], chunk_size=200, chunk_overlap=50)

        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.page_content) <= 200
            assert chunk.metadata["source"] == "test.pdf"

    def test_short_document_not_split(self):
        """Test qu'un document court n'est pas découpé."""
        doc = Document(page_content="Court texte.", metadata={"source": "test.pdf", "page": 1})

        chunks = split_documents([doc], chunk_size=1000, chunk_overlap=100)

        assert len(chunks) == 1
        assert chunks[0].page_content == "Court texte."

    def test_empty_list(self):
        """Test avec une liste vide."""
        chunks = split_documents([])
        assert chunks == []

    def test_metadata_preserved(self):
        """Test que les métadonnées sont préservées après découpage."""
        doc = Document(
            page_content="Un texte suffisamment long. " * 50,
            metadata={"source": "rapport.pdf", "page": 3},
        )

        chunks = split_documents([doc], chunk_size=100, chunk_overlap=20)

        for chunk in chunks:
            assert chunk.metadata["source"] == "rapport.pdf"
            assert chunk.metadata["page"] == 3
