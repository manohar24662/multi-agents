"""Streamlit chat UI for the Agentic LangGraph workflow.

Run from the repository root with:
    uv run streamlit run src/agentic_langgraph/app_ui.py
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from time import perf_counter
from typing import Any

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DB = PROJECT_ROOT / ".langgraph_streamlit_checkpoints.sqlite"
DEFAULT_MAX_ITERATIONS = 10


def _new_thread_id() -> str:
    """Create a thread ID for one independent LangGraph conversation."""
    return str(uuid.uuid4())


def _initialise_session() -> None:
    """Set up only per-browser UI state; no LLM or database work happens here."""
    st.session_state.setdefault("thread_id", _new_thread_id())
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("max_iterations", DEFAULT_MAX_ITERATIONS)


def _start_new_conversation() -> None:
    """Reset the visible chat while preserving older checkpointed conversations."""
    st.session_state["thread_id"] = _new_thread_id()
    st.session_state["chat_messages"] = []


@st.cache_resource(show_spinner=False)
def _workflow(checkpoint_path: str) -> Any:
    """Create one local, cached LangGraph workflow for Streamlit's server process."""
    from agentic_langgraph.graph import create_graph
    from agentic_langgraph.main import create_sqlite_checkpointer

    checkpointer = create_sqlite_checkpointer(checkpoint_path)
    return create_graph(checkpointer=checkpointer)


def _rag_label() -> tuple[str, str]:
    """Describe RAG configuration without making a network call on every rerun."""
    enabled = os.getenv("RAG_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
    configured = bool(
        os.getenv("QDRANT_CLUSTER_ENDPOINT") and os.getenv("QDRANT_API_KEY")
    )
    if enabled and configured:
        return "RAG retrieval is enabled", "success"
    if enabled:
        return "RAG is enabled but Qdrant needs configuration", "warning"
    return "RAG retrieval is disabled", "info"


def _show_rag_status() -> None:
    label, level = _rag_label()
    if level == "success":
        st.success(label, icon=":material/database:")
    elif level == "warning":
        st.warning(label, icon=":material/warning:")
    else:
        st.info(label, icon=":material/info:")


def _render_history() -> None:
    """Redraw the current browser-session chat without rerunning any agents."""
    for message in st.session_state["chat_messages"]:
        avatar = None if message["role"] == "user" else ":material/smart_toy:"
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("agents"):
                st.caption(
                    "Completed by: " + ", ".join(message["agents"]).replace("_", " ")
                )


def _run_workflow(task: str) -> dict[str, Any]:
    """Run one task in the selected persistent LangGraph thread."""
    from agentic_langgraph.main import build_turn_input

    graph = _workflow(str(CHECKPOINT_DB))
    config = {"configurable": {"thread_id": st.session_state["thread_id"]}}
    return graph.invoke(
        build_turn_input(task, st.session_state["max_iterations"]),
        config=config,
    )


def _render_result(task: str) -> None:
    """Execute agents after an explicit user submission and render their response."""
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        started_at = perf_counter()
        with st.status(
            ":shimmer[Preparing your task-specific workflow]",
            expanded=True,
            type="compact",
        ) as workflow_status:
            st.write("The planner is selecting only the agents this task needs.")
            st.write("Private RAG context is used only when it is relevant and available.")
            try:
                result = _run_workflow(task)
            except Exception as error:
                workflow_status.update(
                    label="Workflow stopped unexpectedly",
                    state="error",
                    expanded=True,
                )
                st.error(
                    "The workflow could not start. Check the terminal for technical details, "
                    "then try again.",
                    title="Workflow error",
                )
                return

            elapsed = perf_counter() - started_at
            completed_agents = list(result.get("completed_agents", []))
            if error := result.get("error"):
                workflow_status.write(
                    "Completed before stopping: "
                    + (", ".join(completed_agents).replace("_", " ") or "No worker agent")
                )
                workflow_status.update(
                    label="Workflow could not finish",
                    state="error",
                    expanded=True,
                )
                st.error(error, title="Workflow error")
                return

            workflow_status.write(
                "Completed agents: "
                + (", ".join(completed_agents).replace("_", " ") or "Writer")
            )
            workflow_status.update(
                label=f"Response ready in {elapsed:.1f} seconds",
                state="complete",
                expanded=False,
            )

        report = str(result.get("final_report", "")).strip()
        if not report:
            st.warning(
                "The workflow finished without a final response. Try asking again.",
                title="No response produced",
            )
            return

        st.markdown(report)
        st.session_state["chat_messages"].append(
            {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": report,
                "agents": completed_agents,
            }
        )


st.set_page_config(
    page_title="Agentic System",
    page_icon=":material/account_tree:",
    layout="wide",
    initial_sidebar_state="expanded",
)

_initialise_session()

with st.sidebar:
    st.title("Agentic System")
    st.caption("A task-specific multi-agent assistant.")

    st.button(
        "New conversation",
        icon=":material/edit_square:",
        type="primary",
        width="stretch",
        on_click=_start_new_conversation,
    )
    st.slider(
        "Maximum workflow steps",
        min_value=1,
        max_value=10,
        key="max_iterations",
        help="Stops the supervisor after this many routing decisions.",
    )

   
   
    

    with st.expander("Conversation details"):
        st.caption("Current LangGraph thread ID")
        st.code(st.session_state["thread_id"], language=None)
        st.caption("Use New conversation to start a separate memory thread.")

    with st.expander("How it works"):
        st.markdown(
            "1. The planner chooses suitable agents.\n"
            "2. Research, analysis, and RAG run only when useful.\n"
            "3. The writer returns the final response."
        )

st.title("Ask your agent team")
st.caption(
    "Ask a question, request a report, or ask about your ingested documents. "
    "Your conversation continues within this browser session."
)

if not st.session_state["chat_messages"]:
    st.info(
        "Try: “Summarize my Agents document” or “Explain the benefits of AI in healthcare.”",
        title="Ready for a task",
    )

_render_history()

if prompt := st.chat_input(
    "Agents are here to help any tasks, Try Us",
    key="task_input",
    max_chars=4_000,
    submit_mode="disable",
):
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        st.warning("Enter a task before submitting.", title="Task required")
    else:
        st.session_state["chat_messages"].append(
            {"id": uuid.uuid4().hex, "role": "user", "content": cleaned_prompt}
        )
        with st.chat_message("user"):
            st.markdown(cleaned_prompt)
        _render_result(cleaned_prompt)
