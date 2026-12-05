"""Workflow LangGraph : classe la demande puis l'oriente vers la bonne branche."""
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.messages import analyze_message
from app.rag import answer_question


class State(TypedDict, total=False):
    user_input: str
    route: str
    result: dict[str, Any]


def classify_input(state: State) -> dict:
    """Nœud de classification : règle simple et déterministe (pas d'appel LLM)."""
    text = (state.get("user_input") or "").strip()
    if not text:
        route = "invalid"
    elif text.startswith(("{", "[")):
        route = "message"  # ressemble à du JSON : analyse d'un message simulé
    else:
        route = "question"  # sinon : question documentaire
    return {"route": route}


def build_graph(llm=None, vectorstore=None):
    def rag_node(state: State) -> dict:
        result = answer_question(state["user_input"].strip(), llm=llm, vectorstore=vectorstore)
        return {"result": {"kind": "question", **result}}

    def message_node(state: State) -> dict:
        return {"result": {"kind": "message", **analyze_message(state["user_input"], llm=llm)}}

    def reject_node(state: State) -> dict:
        return {"result": {"kind": "invalid", "error": "Entrée vide : saisissez une question ou un message JSON."}}

    graph = StateGraph(State)
    graph.add_node("classify", classify_input)
    graph.add_node("rag", rag_node)
    graph.add_node("message", message_node)
    graph.add_node("reject", reject_node)

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify",
        lambda state: state["route"],
        {"question": "rag", "message": "message", "invalid": "reject"},
    )
    for node in ("rag", "message", "reject"):
        graph.add_edge(node, END)
    return graph.compile()


def run(user_input, graph=None):
    """Exécute le workflow et retourne l'état final {user_input, route, result}."""
    return (graph or build_graph()).invoke({"user_input": user_input})


if __name__ == "__main__":
    import sys

    final = run(" ".join(sys.argv[1:]))
    print("Branche :", final["route"])
    print(final["result"])