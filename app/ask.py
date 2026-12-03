"""Pose une question à l'assistant (RAG complet).

Usage : python -m app.ask "What is a DENM message?"
"""
import sys

from app.rag import answer_question

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is a DENM message?"
    result = answer_question(question)
    print(f"Question : {question}\n")
    print(result["answer"], "\n")
    if result["sources"]:
        print("Sources :")
        for i, s in enumerate(result["sources"], start=1):
            page = f", page {s['page']}" if s["page"] else ""
            print(f"  [{i}] {s['source']}{page} (distance {s['distance']})")