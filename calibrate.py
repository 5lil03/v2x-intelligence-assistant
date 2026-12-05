"""Affiche la meilleure distance de chaque question pour fixer MAX_DISTANCE.

Usage : python calibrate.py
"""
from app.vectorstore import search_docs

DANS_LE_SUJET = [
    "What is a DENM message?",
    "Quelle est la différence entre CAM et DENM ?",
    "What is the purpose of the Cooperative Awareness service?",
    "Qu'est-ce que le V2I ?",
    "How is a DENM triggered and terminated?",
    "Quels sont des exemples de cas d'usage de sécurité routière en C-V2X ?",
]

HORS_SUJET = [
    "recette de pizza",
    "Qui a gagné la dernière Coupe du monde de football ?",
    "Quelle est la capitale de l'Australie ?",
    "Comment faire un gâteau au chocolat ?",
    "What is the best smartphone to buy?",
    "How do I train a neural network for image classification?",
]

for label, questions in [("DANS LE SUJET", DANS_LE_SUJET), ("HORS SUJET", HORS_SUJET)]:
    print(label)
    for q in questions:
        meilleure = search_docs(q, k=1)[0][1]
        print(f"  {meilleure:.3f}  {q}")