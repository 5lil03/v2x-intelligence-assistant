"""Interface Streamlit. Lancement : python -m streamlit run streamlit_app.py"""
from pathlib import Path

import streamlit as st

from app.graph import build_graph

EXAMPLES_DIR = Path(__file__).parent / "data" / "messages"
ROUTE_LABELS = {
    "question": "RAG (question documentaire)",
    "message": "Analyse de message simulé",
    "invalid": "Entrée invalide",
}

st.set_page_config(page_title="Automotive V2X Intelligence Assistant", layout="wide")


@st.cache_resource
def get_graph():
    return build_graph()


def load_example():
    name = st.session_state.get("example", "(aucun)")
    if name != "(aucun)":
        st.session_state["user_input"] = (EXAMPLES_DIR / name).read_text(encoding="utf-8-sig")


def load_uploaded():
    uploaded = st.session_state.get("uploaded")
    if uploaded is not None:
        st.session_state["user_input"] = uploaded.getvalue().decode("utf-8-sig")


def show_question(result):
    if not result["grounded"]:
        st.info(result["answer"])
        return
    st.markdown(result["answer"])
    with st.expander(f"Sources consultées ({len(result['sources'])})"):
        for i, s in enumerate(result["sources"], start=1):
            page = f", page {s['page']}" if s["page"] else ""
            st.markdown(f"**[{i}] {s['source']}{page}** (distance {s['distance']})")
            st.caption(s["extract"] + "...")


def show_message(result):
    if not result["valid"]:
        st.error("Message invalide ou incomplet : aucune interprétation n'est produite.")
        for error in result["errors"]:
            st.write(f"- {error}")
        return
    analysis = result["analysis"]
    st.subheader("Résumé")
    st.write(analysis["summary"])
    st.subheader("Interprétation")
    st.write(analysis["interpretation"])
    st.subheader("Intérêt pour la sécurité routière")
    st.write(analysis["road_safety_interest"])
    st.subheader("Informations absentes ou incertaines")
    st.write(analysis["uncertainties"])
    with st.expander("Message analysé"):
        st.json(result["message"])


st.title("Automotive V2X Intelligence Assistant")
st.caption(
    "Prototype pédagogique : messages simulés, aucune décision de conduite. "
    "Les réponses générées par un LLM peuvent contenir des erreurs : vérifiez-les avec les sources."
)

st.session_state.setdefault("user_input", "")
examples = ["(aucun)"] + sorted(p.name for p in EXAMPLES_DIR.glob("*.json"))
col1, col2 = st.columns(2)
col1.selectbox("Charger un exemple de message", examples, key="example", on_change=load_example)
col2.file_uploader("... ou charger un fichier JSON", type=["json"], key="uploaded", on_change=load_uploaded)

st.text_area("Votre question sur le V2X, ou un message simulé au format JSON", key="user_input", height=220)

if st.button("Envoyer", type="primary"):
    try:
        with st.spinner("Traitement en cours..."):
            final = get_graph().invoke({"user_input": st.session_state["user_input"]})
    except Exception as exc:  # noqa: BLE001
        st.error(f"Erreur pendant le traitement ({exc.__class__.__name__}). Réessayez dans un instant.")
        st.caption(str(exc)[:300])
    else:
        st.caption(f"Branche LangGraph utilisée : {ROUTE_LABELS[final['route']]}")
        result = final["result"]
        if result["kind"] == "question":
            show_question(result)
        elif result["kind"] == "message":
            show_message(result)
        else:
            st.warning(result["error"])