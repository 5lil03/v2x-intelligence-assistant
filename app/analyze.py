"""Analyse un message V2X simulé stocké dans un fichier JSON.

Usage : python -m app.analyze data\messages\accident_valide.json
"""
import sys
from pathlib import Path

from app.messages import analyze_message

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage : python -m app.analyze <fichier.json>")
    result = analyze_message(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    if not result["valid"]:
        print("Message invalide ou incomplet, aucune interprétation produite :")
        for error in result["errors"]:
            print(f"  - {error}")
    else:
        analysis = result["analysis"]
        print(f"Résumé : {analysis['summary']}\n")
        print(f"Interprétation : {analysis['interpretation']}\n")
        print(f"Intérêt pour la sécurité routière : {analysis['road_safety_interest']}\n")
        print(f"Incertitudes : {analysis['uncertainties']}")