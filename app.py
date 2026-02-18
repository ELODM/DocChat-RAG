"""
DocChat RAG - Chatbot Intelligent sur Documents PDF
Point d'entrée principal de l'application Streamlit.
"""

import streamlit as st

from src.pdf_loader import load_pdfs
from src.text_splitter import split_documents
from src.vector_store import create_vector_store, load_vector_store
from src.chat_chain import create_chat_chain
from config.settings import Settings


def init_session_state():
    """Initialise les variables de session Streamlit."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "chat_chain" not in st.session_state:
        st.session_state.chat_chain = None
    if "documents_processed" not in st.session_state:
        st.session_state.documents_processed = False


def render_sidebar():
    """Affiche la barre latérale avec l'upload de fichiers."""
    with st.sidebar:
        st.header("Documents PDF")
        st.markdown("Chargez vos documents PDF pour commencer à les interroger.")

        uploaded_files = st.file_uploader(
            "Choisir des fichiers PDF",
            type=["pdf"],
            accept_multiple_files=True,
            help="Formats acceptés : PDF uniquement",
        )

        if uploaded_files:
            st.info(f"{len(uploaded_files)} fichier(s) sélectionné(s)")

        if st.button("Traiter les documents", disabled=not uploaded_files):
            process_documents(uploaded_files)

        if st.session_state.documents_processed:
            st.success("Documents indexés et prêts !")

        st.divider()
        st.markdown("### Paramètres")
        st.session_state.model_name = st.selectbox(
            "Modèle LLM",
            options=["gpt-3.5-turbo", "gpt-4", "gpt-4-turbo"],
            index=0,
        )
        st.session_state.temperature = st.slider(
            "Température", min_value=0.0, max_value=1.0, value=0.2, step=0.1
        )

    return uploaded_files


def process_documents(uploaded_files):
    """Traite les documents PDF uploadés : extraction, découpage, indexation."""
    with st.spinner("Extraction du texte des PDF..."):
        documents = load_pdfs(uploaded_files)

    if not documents:
        st.error("Aucun texte n'a pu être extrait des documents.")
        return

    with st.spinner("Découpage du texte en segments..."):
        chunks = split_documents(documents)

    with st.spinner("Création de l'index vectoriel..."):
        vector_store = create_vector_store(chunks)
        st.session_state.vector_store = vector_store

    st.session_state.chat_chain = create_chat_chain(
        vector_store=vector_store,
        model_name=st.session_state.get("model_name", Settings.MODEL_NAME),
        temperature=st.session_state.get("temperature", Settings.TEMPERATURE),
    )
    st.session_state.documents_processed = True
    st.session_state.messages = []


def render_chat():
    """Affiche l'interface de chat et gère les interactions."""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- {source}")

    if prompt := st.chat_input(
        "Posez votre question sur les documents...",
        disabled=not st.session_state.documents_processed,
    ):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Recherche en cours..."):
                response = st.session_state.chat_chain.invoke(prompt)

            answer = response["answer"]
            sources = response.get("sources", [])

            st.markdown(answer)
            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"- {source}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )


def main():
    """Point d'entrée principal."""
    st.set_page_config(
        page_title="DocChat RAG",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("DocChat RAG")
    st.caption("Chatbot intelligent sur documents PDF — Powered by RAG & LangChain")

    init_session_state()
    render_sidebar()

    if not st.session_state.documents_processed:
        st.info(
            "Chargez des documents PDF dans la barre latérale, "
            "puis cliquez sur **Traiter les documents** pour commencer."
        )
    else:
        render_chat()


if __name__ == "__main__":
    main()
