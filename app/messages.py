"""Messages V2X simulés : validation de la structure puis analyse par le LLM."""
import json
from datetime import datetime
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.rag import get_llm


class V2XMessage(BaseModel):
    """Structure attendue d'un message simulé (inspirée des messages DENM, sans les implémenter)."""

    model_config = ConfigDict(extra="forbid")  # un champ inconnu est signalé comme erreur

    event_type: Literal[
        "accident", "roadworks", "traffic_jam", "slippery_road", "vehicle_breakdown", "adverse_weather"
    ]
    description: str = Field(min_length=5)
    zone: str = Field(min_length=2)  # zone fictive
    severity: Literal["low", "medium", "high"]
    message_id: str | None = None
    timestamp: datetime | None = None


class MessageAnalysis(BaseModel):
    """Sortie structurée demandée au LLM."""

    summary: str = Field(description="Résumé de l'événement en 1 à 2 phrases.")
    interpretation: str = Field(
        description="Ce que le message signale et ce que cela peut impliquer pour les usagers de la zone."
    )
    road_safety_interest: str = Field(
        description="Intérêt potentiel de ce type de message pour la sécurité routière."
    )
    uncertainties: str = Field(
        description="Informations absentes ou incertaines : ce que le message ne permet pas de savoir."
    )


PROMPT = """You analyse SIMULATED V2X road-event messages for an educational prototype \
(inspired by DENM-style event notifications).

Rules:
- Use only the fields of the message below. Never invent locations, causes, times or numbers \
that are not in the message.
- Present the interpretation as an explanation, not as certain facts, and say what the message does not tell.
- Do not give driving orders: this tool is not an ADAS and makes no driving decision.
- Write every field in French, clearly and concisely.

MESSAGE (JSON):
{message}"""


def _format_errors(exc):
    errors = []
    for e in exc.errors():
        field = ".".join(str(part) for part in e["loc"])
        kind = e["type"]
        if kind == "missing":
            errors.append(f"Champ obligatoire manquant : '{field}'")
        elif kind == "extra_forbidden":
            errors.append(f"Champ inconnu : '{field}'")
        elif kind == "literal_error":
            expected = e.get("ctx", {}).get("expected", "").replace(" or ", " ou ")
            errors.append(f"Valeur invalide pour '{field}' : {e['input']!r} (valeurs acceptées : {expected})")
        elif kind in ("string_too_short", "string_type"):
            errors.append(f"Le champ '{field}' est vide, trop court ou n'est pas un texte")
        else:
            errors.append(f"Champ '{field}' invalide : {e['msg']}")
    return errors


def parse_message(raw):
    """Retourne (message validé ou None, liste d'erreurs en français)."""
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, [f"JSON invalide (ligne {exc.lineno}, colonne {exc.colno}) : {exc.msg}"]
    else:
        data = raw
    if not isinstance(data, dict):
        return None, ["Le message doit être un objet JSON de la forme { ... }."]
    try:
        return V2XMessage.model_validate(data), []
    except ValidationError as exc:
        return None, _format_errors(exc)


def analyze_message(raw, llm=None):
    """Valide le message ; si et seulement s'il est valide, demande son analyse au LLM."""
    message, errors = parse_message(raw)
    if errors:  # message incomplet ou mal formé : aucune interprétation n'est produite
        return {"valid": False, "errors": errors, "message": None, "analysis": None}

    prompt = ChatPromptTemplate.from_messages([("system", PROMPT), ("human", "Analyse this message.")])
    chain = prompt | (llm or get_llm()).with_structured_output(MessageAnalysis)
    analysis = chain.invoke({"message": message.model_dump_json(indent=2, exclude_none=True)})
    if analysis is None:
        raise RuntimeError("Le modèle n'a pas renvoyé d'analyse exploitable. Réessayez.")
    return {
        "valid": True,
        "errors": [],
        "message": message.model_dump(mode="json", exclude_none=True),
        "analysis": analysis.model_dump(),
    }