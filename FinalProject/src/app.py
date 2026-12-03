"""Local Streamlit interface for StackScout."""

import json
from pathlib import Path
from uuid import uuid4

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from PIL import Image, ImageOps

from graph import build
from memory import DecisionMemory

ROUTES = {
    "stack": "Apilar",
    "ask": "Pendiente",
    "reshoot": "Repetir toma",
    "error": "Revisar manualmente",
}


def pick_folder():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.wm_attributes("-topmost", True)
        folder = filedialog.askdirectory(parent=root, title="Selecciona la carpeta del espécimen")
    finally:
        root.destroy()
    if folder:
        st.session_state.specimen_folder = folder


def analyze(folder_text):
    try:
        if not folder_text.strip():
            raise ValueError("Selecciona una carpeta para analizar.")
        folder = Path(folder_text.strip().strip('"')).expanduser().resolve(strict=True)
        if not folder.is_dir():
            raise ValueError("La ruta debe apuntar a una carpeta.")
    except (OSError, ValueError) as error:
        st.warning(str(error) if isinstance(error, ValueError) else "No se pudo abrir esa carpeta.")
        return

    config = {"configurable": {"thread_id": str(uuid4())}, "recursion_limit": 500}
    try:
        with st.spinner("Analizando las fotos y consultando a Ollama…"):
            agent = build(memory=DecisionMemory(), checkpointer=MemorySaver())
            result = agent.invoke({"folder": str(folder), "interactive": True}, config)
    except Exception as error:
        st.error(f"No se pudo completar el análisis. {error}")
        return

    st.session_state.run = (agent, config, result)


def show_review(agent, config, result):
    question = result["__interrupt__"][0].value
    state = agent.get_state(config).values
    index = state["idx"]
    shots = state["series"][index]
    st.subheader(f"Revisar {question['series']} · {len(shots)} fotos")
    st.info(question["question"])

    picks = sorted({0, len(shots) // 3, 2 * len(shots) // 3, len(shots) - 1})
    for column, pick in zip(st.columns(len(picks)), picks):
        path = Path(shots[pick]["file"])
        try:
            with Image.open(path) as image:
                image.draft("RGB", (640, 480))
                preview = ImageOps.exif_transpose(image)
                preview.thumbnail((640, 480))
                column.image(preview, caption=path.name, width="stretch")
        except OSError:
            column.caption(f"No se pudo abrir {path.name}.")

    with st.expander("Mediciones de la serie"):
        st.json(state["features"][index])
    note = st.text_input("Nota opcional", key=f"note_{config['configurable']['thread_id']}_{index}")

    stack, reshoot, pending = st.columns(3)
    answer = None
    if stack.button("Apilar", type="primary", width="stretch"):
        answer = f"s: {note}"
    if reshoot.button("Repetir toma", width="stretch"):
        answer = f"r: {note}"
    if pending.button("Dejar pendiente", width="stretch"):
        answer = "pending"

    if answer is not None:
        try:
            with st.spinner("Continuando el análisis…"):
                result = agent.invoke(Command(resume=answer), config)
        except Exception as error:
            st.error(f"No se pudo continuar el análisis. {error}")
        else:
            st.session_state.run = (agent, config, result)
            st.rerun()


def show_report(result):
    folder = Path(result["folder"])
    decisions = result["decisions"]
    st.subheader(f"Resultados · {folder.name}")
    if not decisions:
        st.info("No se encontraron series de al menos tres fotos JPG.")
        return

    rows = [
        {
            "Serie": decision["series"],
            "Fotos": decision.get("shots"),
            "Sugerencia": "Consultar" if decision["route"] == "ask" else ROUTES[decision["route"]],
            "Decisión final": ROUTES[decision.get("final_route", decision["route"])],
            "Confianza": decision.get("confidence"),
            "Nota": decision.get("biologist_note", ""),
        }
        for decision in decisions
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.markdown(result["report"])

    report, data = st.columns(2)
    report.download_button(
        "Descargar reporte", result["report"], "report.md", mime="text/markdown"
    )
    data.download_button(
        "Descargar decisiones",
        json.dumps({"folder": str(folder), "decisions": decisions}, ensure_ascii=False, indent=2),
        "decisions.json",
        mime="application/json",
    )


st.set_page_config(page_title="StackScout", layout="wide")
st.title("StackScout")
st.caption("Revisa series de enfoque para decidir cuáles apilar en PICOLAY.")

if "specimen_folder" not in st.session_state:
    st.session_state.specimen_folder = ""

path_column, picker_column = st.columns([4, 1], vertical_alignment="bottom")
folder_text = path_column.text_input("Carpeta del espécimen", key="specimen_folder")
picker_column.button("Seleccionar carpeta", on_click=pick_folder, width="stretch")
if st.button("Analizar", type="primary"):
    analyze(folder_text)

if "run" in st.session_state:
    agent, config, result = st.session_state.run
    if result.get("__interrupt__"):
        show_review(agent, config, result)
    else:
        show_report(result)
