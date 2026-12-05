"""Indexation : chargement des documents -> découpage -> embeddings -> ChromaDB.

Usage : python -m app.ingest
"""
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app import config
from app.vectorstore import get_vectorstore

SUPPORTED = {".pdf", ".md", ".txt"}
EXCLUDED_FILES = {"sources.md", "readme.md"}  # registre des sources et documentation : pas du contenu à interroger
BATCH_SIZE = 50


def load_documents(docs_dir=config.DOCS_DIR):
    """Lit les .pdf (une page = un Document), .md et .txt du dossier."""
    docs = []
    for path in sorted(Path(docs_dir).glob("*")):
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED or path.name.lower() in EXCLUDED_FILES:
            continue
        if suffix == ".pdf":
            for number, page in enumerate(PdfReader(str(path)).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(
                        Document(page_content=text, metadata={"source": path.name, "page": number})
                    )
        else:
            text = path.read_text(encoding="utf-8")
            docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def _is_table_of_contents(text):
    """Les tables des matières (lignes de points) polluent la recherche : on les écarte."""
    return text.count("....") >= 3


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    return [c for c in chunks if c.page_content.strip() and not _is_table_of_contents(c.page_content)]


def _add_with_retry(vs, batch, retries=8):
    """Réessaie avec attente croissante (limites de quota de l'API gratuite)."""
    for attempt in range(retries):
        try:
            vs.add_documents(batch)
            return
        except Exception as exc:  # noqa: BLE001
            wait = min(5 * 2**attempt, 60)
            print(f"  {exc.__class__.__name__} : nouvel essai dans {wait}s ({attempt + 1}/{retries})")
            time.sleep(wait)
    raise RuntimeError("Indexation impossible après plusieurs essais (quota de l'API ?).")


def build_index(embeddings=None, docs_dir=config.DOCS_DIR, persist_dir=None):
    """(Re)construit la base vectorielle et retourne le nombre de passages indexés."""
    docs = load_documents(docs_dir)
    if not docs:
        raise FileNotFoundError(f"Aucun document (.pdf, .md, .txt) dans {docs_dir}")
    chunks = split_documents(docs)
    print(f"{len(docs)} pages/documents lus, {len(chunks)} passages à indexer")

    vs = get_vectorstore(embeddings, persist_dir)
    vs.delete_collection()  # on repart d'une base propre à chaque exécution
    vs = get_vectorstore(embeddings, persist_dir)

    for i in range(0, len(chunks), BATCH_SIZE):
        _add_with_retry(vs, chunks[i : i + BATCH_SIZE])
        print(f"  {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} passages indexés")
    return len(chunks)


if __name__ == "__main__":
    start = time.time()
    n = build_index()
    print(f"Terminé : {n} passages indexés en {time.time() - start:.0f}s")