"""Tests for Phase 6: Streamlit frontend API helpers and theme config."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from frontend.app import LANGUAGE_OPTIONS, fetch_backend_health, send_chat_request


def test_streamlit_green_theme_and_language_options_configured():
    config_path = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"
    content = config_path.read_text(encoding="utf-8")
    assert "#1B7F4B" in content
    assert "#F4FAF6" in content
    assert set(LANGUAGE_OPTIONS.values()) == {"auto", "english", "urdu", "roman_urdu"}


def test_fetch_backend_health_handles_success_and_failure():
    mock_resp = MagicMock(ok=True)
    mock_resp.json.return_value = {"status": "ok", "indexed_documents": 5}
    with patch("frontend.app.requests.get", return_value=mock_resp):
        result = fetch_backend_health("http://127.0.0.1:8000")
        assert result == {"status": "ok", "indexed_documents": 5}

    with patch("frontend.app.requests.get", side_effect=requests.ConnectionError("down")):
        assert fetch_backend_health("http://127.0.0.1:8000") is None


def test_send_chat_request_posts_payload_and_raises_on_error():
    mock_resp = MagicMock(ok=True)
    mock_resp.json.return_value = {"answer": "Test answer", "sources": []}
    with patch("frontend.app.requests.post", return_value=mock_resp) as post_mock:
        res = send_chat_request(
            backend_url="http://127.0.0.1:8000",
            message="What is hypertension?",
            history=[],
            top_k=4,
            relevance_threshold=0.5,
            qtype_filter="All",
        )
        assert res["answer"] == "Test answer"
        sent_json = post_mock.call_args.kwargs["json"]
        assert "qtype_filter" not in sent_json

    err_resp = MagicMock(ok=False, status_code=503, text="Service Unavailable")
    err_resp.json.return_value = {"detail": "Missing API key"}
    with patch("frontend.app.requests.post", return_value=err_resp):
        with pytest.raises(RuntimeError, match="Missing API key"):
            send_chat_request("http://127.0.0.1:8000", "Hi", [], 3, 0.45, "symptoms")
