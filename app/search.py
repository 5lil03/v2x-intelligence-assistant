"""Recherche dans la base indexée, sans LLM.

Usage : python -m app.search "What is a DENM message?"
"""
import sys

from app.vectorstore import search_docs

if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "What is V2X?"
    print(f"Question : {query}\n")
    for doc, distance in search_docs(query):
        page = doc.metadata.get("page")
        where = doc.metadata.get("source", "?") + (f", page {page}" if page else "")
        extrait = " ".join(doc.page_content.split())[:300]
        print(f"[distance {distance:.3f}] {where}\n{extrait}...\n")