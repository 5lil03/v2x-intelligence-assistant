"""Chaîne RAG : question -> passages pertinents -> réponse du LLM avec sources."""
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app import config
from app.vectorstore import search_docs

NO_INFO_MESSAGE = (
    "Je n'ai pas trouvé d'information suffisante dans la base documentaire "
    "pour répondre à cette question."
)

SYSTEM_PROMPT = """Tu es un assistant spécialisé dans les communications V2X (véhicule-à-tout) \
et la sécurité routière coopérative.

Règles :
1. Réponds uniquement à partir des EXTRAITS ci-dessous. N'ajoute aucun fait absent des extraits.
2. Si les extraits ne permettent pas de répondre à la question, dis-le clairement au lieu de deviner.
3. Cite les extraits utilisés par leur numéro, par exemple [1] ou [2][3].
4. Réponds dans la langue de la question, de façon claire et concise.

EXTRAITS :
{context}"""


def get_llm():
    return ChatGoogleGenerativeAI(model=config.LLM_MODEL, temperature=0, timeout=60, max_retries=1)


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