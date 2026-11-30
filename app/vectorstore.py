"""Accès à la base vectorielle ChromaDB (similarité cosinus)."""
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app import config


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)


def get_vectorstore(embeddings=None, persist_dir=None):
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(persist_dir or config.CHROMA_DIR),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def search_docs(query, k=config.TOP_K, vectorstore=None):
    """Retourne une liste de (passage, distance cosinus), du plus proche au plus éloigné."""
    vs = vectorstore or get_vectorstore()
    return vs.similarity_search_with_score(query, k=k)