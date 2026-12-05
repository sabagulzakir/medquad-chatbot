"""Streamlit chatbot UI for Onco-Neuro Assistant (bilingual English, Urdu, Roman Urdu)."""

from __future__ import annotations

import html
import os
from typing import Any

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

LANGUAGE_OPTIONS = {
    "Auto-detect": "auto",
    "English": "english",
    "Urdu (اردو)": "urdu",
    "Roman Urdu": "roman_urdu",
}

SAMPLE_QUESTIONS = [
    "What are the common symptoms of brain tumors?",
    "What are the warning signs and treatment of stroke?",
    "How is depression diagnosed and treated?",
    "دماغی رسولی یا برین ٹیومر کی علامات کیا ہیں؟",
    "Dimagh ke cancer ya epilepsy ki alamat kya hain?",
]

GREEN_THEME_CSS = """
<style>
    .stApp {
        background-color: #F4FAF6;
        color: #102A1C;
    }
    .med-hero {
        background: linear-gradient(135deg, #145C36 0%, #1B7F4B 65%, #2E9B63 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(20, 92, 54, 0.16);
    }
    .med-hero h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .med-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #E2F5EA;
    }
    .source-card {
        background-color: #FFFFFF;
        border-left: 4px solid #1B7F4B;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 4px rgba(16, 42, 28, 0.08);
    }
    .source-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.45rem;
        font-size: 0.8rem;
    }
    .badge-green {
        background-color: #DDF3E6;
        color: #145C36;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-weight: 600;
    }
    .badge-score {
        background-color: #1B7F4B;
        color: #FFFFFF;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-weight: 600;
    }
    .emergency-box {
        background-color: #FFF0F0;
        border: 2px solid #C62828;
        border-left: 6px solid #C62828;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        color: #6B1111;
        margin-bottom: 0.5rem;
        white-space: pre-wrap;
    }
    .rtl-text {
        direction: rtl;
        text-align: right;
        font-family: 'Noto Nastaliq Urdu', 'Segoe UI', Tahoma, sans-serif;
        line-height: 1.8;
    }
    .disclaimer-box {
        background-color: #E7F5EC;
        border: 1px solid #B6DFC6;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        font-size: 0.82rem;
        color: #16442A;
        margin-top: 0.5rem;
    }
</style>
"""


def fetch_backend_health(backend_url: str) -> dict[str, Any] | None:
    """Query the FastAPI /health endpoint, returning None when unreachable."""
    try:
        resp = requests.get(f"{backend_url}/health", timeout=4)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def send_chat_request(
    backend_url: str,
    message: str,
    history: list[dict[str, str]],
    top_k: int,
    relevance_threshold: float,
    qtype_filter: str | None,
    language: str = "auto",
) -> dict[str, Any]:
    """Send a chat request to the FastAPI backend."""
    payload: dict[str, Any] = {
        "message": message,
        "history": history,
        "top_k": top_k,
        "relevance_threshold": relevance_threshold,
    }
    if qtype_filter and qtype_filter != "All":
        payload["qtype_filter"] = qtype_filter
    if language and language != "auto":
        payload["language"] = language

    resp = requests.post(f"{backend_url}/chat", json=payload, timeout=60)
    if not resp.ok:
        detail = resp.text
        try:
            detail = resp.json().get("detail", detail)
        except ValueError:
            pass
        raise RuntimeError(f"Backend error ({resp.status_code}): {detail}")
    return resp.json()


def render_assistant_message(msg: dict[str, Any]) -> None:
    """Render an assistant response with emergency alert styling, RTL support, and citations."""
    content = msg.get("content", "")
    is_emergency = bool(msg.get("is_emergency", False))
    detected_lang = msg.get("detected_language", "english")

    if is_emergency:
        safe_html = html.escape(content).replace("\n", "<br>")
        rtl_cls = " rtl-text" if detected_lang == "urdu" else ""
        st.markdown(f'<div class="emergency-box{rtl_cls}">{safe_html}</div>', unsafe_allow_html=True)
    elif detected_lang == "urdu":
        safe_html = html.escape(content).replace("\n", "<br>")
        st.markdown(f'<div class="rtl-text">{safe_html}</div>', unsafe_allow_html=True)
    else:
        st.markdown(content)

    if msg.get("sources"):
        render_sources(msg["sources"])


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render expandable source citation cards with title, source name, URL, and snippet."""
    if not sources:
        return

    with st.expander(f"View Verified Medical Sources ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, start=1):
            score_pct = int(round(float(src.get("similarity_score", 0.0)) * 100))
            org = html.escape(str(src.get("source") or "MedQuAD"))
            title = html.escape(str(src.get("title") or src.get("focus") or "Medical Reference"))
            focus = html.escape(str(src.get("focus") or "General Medicine"))
            qtype = html.escape(str(src.get("qtype") or "general"))
            question = html.escape(str(src.get("question") or ""))
            answer = src.get("answer") or src.get("snippet") or ""
            url = str(src.get("url") or "").strip()

            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">
                        <span class="badge-score">Source {idx} • {score_pct}% match</span>
                        <span class="badge-green">{org}</span>
                        <span class="badge-green">{focus}</span>
                        <span class="badge-green">{qtype}</span>
                    </div>
                    <div><strong>Document Title:</strong> {title}</div>
                    <div><strong>Matched Topic/Question:</strong> {question}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write(answer)
            if url:
                st.markdown(f"[Official Source Reference ({src.get('source') or 'Link'})]({url})")


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def main() -> None:
    st.set_page_config(
        page_title="Onco-Neuro Assistant",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(GREEN_THEME_CSS, unsafe_allow_html=True)
    init_session_state()

    with st.sidebar:
        st.header("🌿 Onco-Neuro Controls")
        health = fetch_backend_health(BACKEND_URL)
        if health:
            st.success("Backend Connected")
            col1, col2 = st.columns(2)
            col1.metric("Indexed Docs", health.get("indexed_documents", 0))
            col2.metric(
                "LLM Key",
                "Ready" if health.get("claude_configured") else "Missing",
            )
            st.caption(f"Embedder: `{health.get('embedding_model')}`")
            st.caption(f"LLM: `{health.get('claude_model')}`")
            if health.get("indexed_documents", 0) == 0:
                st.warning("ChromaDB is empty. Run ingestion scripts first.")
        else:
            st.error(f"Backend unreachable at `{BACKEND_URL}`")
            st.caption("Start FastAPI with: `uvicorn src.api:app --reload`")

        st.divider()
        selected_lang_label = st.selectbox(
            "Language Preference",
            options=list(LANGUAGE_OPTIONS.keys()),
            index=0,
            help="Auto-detects English, Urdu (اردو), or Roman Urdu, or forces your chosen reply language.",
        )
        selected_language = LANGUAGE_OPTIONS[selected_lang_label]

        top_k = st.slider("Top-K Retrieved Sources", min_value=1, max_value=10, value=5, step=1)
        relevance_threshold = st.slider(
            "Relevance Threshold",
            min_value=0.0,
            max_value=0.95,
            value=0.45,
            step=0.05,
            help="Minimum cosine similarity required for a medical passage to be used.",
        )
        qtype_filter = st.selectbox(
            "Question Type Filter",
            options=["All", "information", "symptoms", "treatment", "prevention", "causes", "diagnosis"],
            index=0,
        )

        st.divider()
        st.subheader("Sample Questions")
        for sample in SAMPLE_QUESTIONS:
            if st.button(sample, use_container_width=True):
                st.session_state.pending_prompt = sample

        st.divider()
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = None
            st.rerun()

    st.markdown(
        """
        <div class="med-hero">
            <h1>🌿 Onco-Neuro Assistant</h1>
            <p>Bilingual (English, Urdu & Roman Urdu) evidence-based assistant for Cancer & Oncology, Neurological Disorders, and Mental & Brain Health — grounded in WHO, NHS, MedlinePlus, and NIH MedQuAD.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.messages:
        st.info(
            "Ask a question in English, Urdu (اردو), or Roman Urdu about oncology, neurological disorders, "
            "or mental & brain health, or select a sample question from the sidebar."
        )

    for msg in st.session_state.messages:
        avatar = "🧑‍⚕️" if msg["role"] == "user" else "🌿"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant":
                render_assistant_message(msg)
            else:
                st.markdown(msg["content"])

    user_input = st.chat_input(
        "Ask in English, Urdu, or Roman Urdu (e.g., What are the symptoms of brain tumors?)"
    )
    prompt = user_input or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt:
        history_payload = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages
        ]

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑‍⚕️"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🌿"):
            with st.spinner("Validating query, checking safety, and retrieving verified medical evidence..."):
                try:
                    result = send_chat_request(
                        backend_url=BACKEND_URL,
                        message=prompt,
                        history=history_payload,
                        top_k=top_k,
                        relevance_threshold=relevance_threshold,
                        qtype_filter=qtype_filter,
                        language=selected_language,
                    )
                    assistant_msg = {
                        "role": "assistant",
                        "content": result.get("answer", ""),
                        "sources": result.get("sources", []),
                        "top_score": result.get("top_score", 0.0),
                        "is_emergency": result.get("is_emergency", False),
                        "detected_language": result.get("detected_language", "english"),
                        "response_type": result.get("response_type", "medical_answer"),
                    }
                    render_assistant_message(assistant_msg)
                    st.session_state.messages.append(assistant_msg)
                except Exception as exc:
                    error_msg = f"Unable to process request: {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_msg, "sources": []}
                    )

    st.markdown(
        '<div class="disclaimer-box"><strong>Medical Disclaimer:</strong> '
        "Answers are generated from verified educational sources (WHO, NHS, MedlinePlus, and NIH MedQuAD) "
        "for informational purposes only. Always consult a qualified healthcare professional for diagnosis or treatment.</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
