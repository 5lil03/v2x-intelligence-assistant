"""Chaîne RAG : question -> passages pertinents -> réponse du LLM avec sources."""
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app import config
from app.vectorstore import search_docs

NO_INFO_MESSAGE = (
    "Je n'ai pas trouvé d'information suffisante dans la base documentaire "
    "pour répondre à cette question."
)

SYSTEM_PROMPT = """You are an assistant specialised in V2X (vehicle-to-everything) communications \
and cooperative road safety.

Rules:
1. Answer only from the EXCERPTS below. Do not add facts that are not in the excerpts.
2. If the excerpts do not allow answering the question, say so clearly instead of guessing.
3. Cite the excerpts you used by number, for example [1] or [2][3].
4. Write your answer in the same language as the user's question (French question -> French answer, \
English question -> English answer), even though the excerpts are in English.
5. Be clear and concise.

EXCERPTS:
{context}"""

def get_llm():
    return ChatGoogleGenerativeAI(model=config.LLM_MODEL, timeout=60, max_retries=1)


def format_context(results):
    """Numérote les passages et indique leur provenance pour que le LLM puisse les citer."""
    blocks = []
    for i, (doc, _distance) in enumerate(results, start=1):
        page = doc.metadata.get("page")
        where = doc.metadata.get("source", "?") + (f", page {page}" if page else "")
        blocks.append(f"[{i}] ({where})\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def answer_question(question, llm=None, vectorstore=None, max_distance=None, k=None):
    """Retourne {"answer": str, "sources": [...], "grounded": bool}."""
    max_distance = config.MAX_DISTANCE if max_distance is None else max_distance
    results = search_docs(question, k=k or config.TOP_K, vectorstore=vectorstore)
    relevant = [(doc, dist) for doc, dist in results if dist <= max_distance]

    if not relevant:  # rien d'assez proche : on n'appelle même pas le LLM
        return {"answer": NO_INFO_MESSAGE, "sources": [], "grounded": False}

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])
    reply = (prompt | (llm or get_llm())).invoke(
        {"context": format_context(relevant), "question": question}
    )
    sources = [
        {
            "source": doc.metadata.get("source", "?"),
            "page": doc.metadata.get("page"),
            "distance": round(dist, 3),
            "extract": " ".join(doc.page_content.split())[:300],
        }
        for doc, dist in relevant
    ]
    return {"answer": reply.text, "sources": sources, "grounded": True}