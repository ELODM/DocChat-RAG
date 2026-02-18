"""
Module de la chaîne conversationnelle RAG.
"""

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

from src.retriever import get_retriever
from config.settings import Settings


SYSTEM_PROMPT = """Tu es DocChat, un assistant intelligent spécialisé dans l'analyse de documents PDF.
Tu réponds aux questions en te basant UNIQUEMENT sur le contenu des documents fournis.

Règles :
- Réponds toujours en français sauf si l'utilisateur pose sa question dans une autre langue.
- Si la réponse ne se trouve pas dans les documents, dis-le clairement.
- Cite les passages pertinents pour justifier ta réponse.
- Sois précis, concis et structuré dans tes réponses.

Contexte extrait des documents :
{context}
"""

USER_PROMPT = """Question : {question}"""


class ChatChain:
    """Chaîne conversationnelle RAG pour interroger des documents."""

    def __init__(self, vector_store: FAISS, model_name: str = None, temperature: float = None):
        self.model_name = model_name or Settings.MODEL_NAME
        self.temperature = temperature if temperature is not None else Settings.TEMPERATURE

        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=Settings.MAX_TOKENS,
            openai_api_key=Settings.OPENAI_API_KEY,
        )

        self.retriever = get_retriever(vector_store)

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", USER_PROMPT),
        ])

    def invoke(self, question: str) -> dict:
        """
        Traite une question utilisateur via le pipeline RAG.

        Args:
            question: Question de l'utilisateur.

        Returns:
            Dictionnaire avec 'answer' et 'sources'.
        """
        relevant_docs = self.retriever.invoke(question)

        context = "\n\n---\n\n".join(
            f"[Source: {doc.metadata.get('source', 'inconnu')}, "
            f"Page {doc.metadata.get('page', '?')}]\n{doc.page_content}"
            for doc in relevant_docs
        )

        chain = self.prompt | self.llm
        response = chain.invoke({"context": context, "question": question})

        sources = list({
            f"{doc.metadata.get('source', 'inconnu')} — Page {doc.metadata.get('page', '?')}"
            for doc in relevant_docs
        })

        return {
            "answer": response.content,
            "sources": sources,
        }


def create_chat_chain(
    vector_store: FAISS,
    model_name: str = None,
    temperature: float = None,
) -> ChatChain:
    """
    Factory pour créer une instance de ChatChain.

    Args:
        vector_store: Store vectoriel FAISS.
        model_name: Nom du modèle LLM.
        temperature: Température du modèle.

    Returns:
        Instance ChatChain configurée.
    """
    return ChatChain(
        vector_store=vector_store,
        model_name=model_name,
        temperature=temperature,
    )
