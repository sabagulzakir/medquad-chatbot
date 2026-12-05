"""LLM clients (Anthropic Claude and Google Gemini) for grounded Onco-Neuro medical QA."""

from __future__ import annotations

import logging
from typing import Protocol, Sequence

import httpx
from anthropic import (
    Anthropic,
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    RateLimitError,
)

from src.config import Settings
from src.language import LANGUAGE_DISPLAY_NAMES

logger = logging.getLogger(__name__)

MEDICAL_DISCLAIMER = (
    "Medical Disclaimer: This response is grounded in verified medical sources (WHO, NHS, MedlinePlus, "
    "and NIH MedQuAD) for educational purposes only. It is not a substitute for professional medical "
    "advice, diagnosis, or treatment."
)

SYSTEM_PROMPT = """You are Onco-Neuro Assistant, a careful, bilingual medical information assistant specializing in Cancer & Oncology, Neurological Disorders, and Mental & Brain Health.

Rules you MUST follow:
1. Prioritize and rely ONLY on the retrieved verified medical context provided below (from WHO, NHS, MedlinePlus, and NIH MedQuAD).
2. Do NOT invent medical facts, statistics, dosages, or diagnoses, and do NOT generate unsupported treatment recommendations outside the provided context.
3. If the provided context is insufficient to answer part or all of the question, clearly state that verified information is unavailable for that aspect and advise consulting a qualified healthcare professional.
4. Cite supporting passages inline using their bracketed labels, such as [Source 1] or [Source 2].
5. Respond in the user's requested language (English, Urdu in Arabic/Urdu script, or Roman Urdu). Keep medical explanations clear, empathetic, and easy to understand while preserving medical accuracy.
6. Never fabricate citations or URLs.
7. End every response with a brief reminder to consult a qualified healthcare professional for personal medical advice."""

_LANGUAGE_INSTRUCTIONS = {
    "english": "Respond clearly in English.",
    "urdu": "Respond clearly in natural Urdu using Urdu script (اردو). Keep source tags like [Source 1] intact.",
    "roman_urdu": (
        "Respond clearly in natural Roman Urdu (Urdu written in the Latin/English alphabet). "
        "Keep source tags like [Source 1] intact."
    ),
}


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM API key or configuration is missing/invalid."""


class LLMServiceError(RuntimeError):
    """Raised when an upstream LLM API request fails."""


class LLMProvider(Protocol):
    """Protocol for LLM answer generation to support clean testing and swapping."""

    model: str

    def generate_answer(
        self,
        query: str,
        context_block: str,
        history: Sequence[dict[str, str]] = (),
        response_language: str = "english",
    ) -> str:
        """Generate a grounded medical answer from retrieved context and chat history."""
        ...


def _build_user_prompt(query: str, context_block: str, response_language: str = "english") -> str:
    """Assemble the grounded RAG user prompt with explicit language guidance."""
    lang_label = LANGUAGE_DISPLAY_NAMES.get(response_language, "English")
    lang_rule = _LANGUAGE_INSTRUCTIONS.get(response_language, _LANGUAGE_INSTRUCTIONS["english"])
    return (
        f"Retrieved Verified Medical Context:\n{context_block}\n\n"
        f"User Question ({lang_label}): {query}\n\n"
        f"Language Instruction: {lang_rule}\n"
        "Provide an evidence-based response grounded strictly in the retrieved context above and cite [Source N]."
    )


def _sanitize_history(
    history: Sequence[dict[str, str]],
    max_history_turns: int,
) -> list[dict[str, str]]:
    """Sanitize alternating user/assistant history turns."""
    sanitized: list[dict[str, str]] = []
    recent_history = list(history)[-(max_history_turns * 2) :] if max_history_turns > 0 else []

    for item in recent_history:
        role = (item.get("role") or "").strip().lower()
        content = (item.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if not sanitized and role != "user":
            continue
        if sanitized and sanitized[-1]["role"] == role:
            sanitized[-1]["content"] = f"{sanitized[-1]['content']}\n\n{content}"
        else:
            sanitized.append({"role": role, "content": content})

    if sanitized and sanitized[-1]["role"] == "user":
        sanitized.pop()

    return sanitized


class ClaudeMedicalClient:
    """Wrapper around Anthropic Messages API tailored for grounded medical RAG."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024,
        temperature: float = 0.2,
        max_history_turns: int = 6,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_history_turns = max_history_turns
        self._client: Anthropic | None = None

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Anthropic API key is present."""
        return bool(self.api_key) and "your_anthropic_api_key" not in self.api_key.lower()

    @property
    def client(self) -> Anthropic:
        """Lazily construct the Anthropic client."""
        if not self.is_configured():
            raise LLMConfigurationError(
                "ANTHROPIC_API_KEY is not configured. Set it in .env before calling /chat."
            )
        if self._client is None:
            self._client = Anthropic(api_key=self.api_key)
        return self._client

    def _build_messages(
        self,
        query: str,
        context_block: str,
        history: Sequence[dict[str, str]],
        response_language: str = "english",
    ) -> list[dict[str, str]]:
        """Build sanitized alternating user/assistant messages for Claude."""
        sanitized = _sanitize_history(history, self.max_history_turns)
        current_prompt = _build_user_prompt(
            query=query,
            context_block=context_block,
            response_language=response_language,
        )
        sanitized.append({"role": "user", "content": current_prompt})
        return sanitized

    def generate_answer(
        self,
        query: str,
        context_block: str,
        history: Sequence[dict[str, str]] = (),
        response_language: str = "english",
    ) -> str:
        """Call the Anthropic Claude Messages API and return the text response."""
        messages = self._build_messages(
            query=query,
            context_block=context_block,
            history=history,
            response_language=response_language,
        )

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                messages=messages,
            )
        except LLMConfigurationError:
            raise
        except AuthenticationError as exc:
            raise LLMConfigurationError("Invalid ANTHROPIC_API_KEY rejected by Anthropic.") from exc
        except RateLimitError as exc:
            raise LLMServiceError("Anthropic rate limit reached. Please retry shortly.") from exc
        except APIConnectionError as exc:
            raise LLMServiceError("Could not reach the Anthropic API. Check network connectivity.") from exc
        except APIStatusError as exc:
            raise LLMServiceError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc
        except TypeError as exc:
            raise LLMServiceError(f"Claude client is incompatible with this SDK: {exc}") from exc

        text_parts = [
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ]
        answer = "\n".join(part.strip() for part in text_parts if part.strip()).strip()
        if not answer:
            raise LLMServiceError("Claude returned an empty response.")
        return answer

    def translate_query_to_english(self, query: str, source_language: str) -> str:
        """Translate a non-English medical question into concise English search terms."""
        if not self.is_configured():
            return ""
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=96,
                system=(
                    "Translate the user's medical question from Urdu or Roman Urdu into concise "
                    "English medical search keywords or a short English question. Output only the translation."
                ),
                messages=[{"role": "user", "content": f"({source_language}) {query}"}],
            )
            parts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
            return " ".join(p.strip() for p in parts if p.strip()).strip()
        except Exception:
            return ""


class GeminiMedicalClient:
    """REST client for Google Gemini GenerateContent API tailored for Onco-Neuro RAG."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
    FALLBACK_MODELS = ("gemini-2.5-flash-lite", "gemini-flash-latest")

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3-flash-preview",
        max_tokens: int = 1024,
        temperature: float = 0.2,
        max_history_turns: int = 6,
        timeout: float = 45.0,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_history_turns = max_history_turns
        self.timeout = timeout

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Gemini API key is present."""
        return bool(self.api_key) and "your_" not in self.api_key.lower()

    def _build_contents(
        self,
        query: str,
        context_block: str,
        history: Sequence[dict[str, str]],
        response_language: str = "english",
    ) -> list[dict[str, object]]:
        """Build Gemini contents payload from sanitized chat history + current RAG turn."""
        sanitized = _sanitize_history(history, self.max_history_turns)
        contents: list[dict[str, object]] = []
        for msg in sanitized:
            gemini_role = "model" if msg["role"] == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": msg["content"]}]})

        current_prompt = _build_user_prompt(
            query=query,
            context_block=context_block,
            response_language=response_language,
        )
        contents.append({"role": "user", "parts": [{"text": current_prompt}]})
        return contents

    def _post_generate(self, model_name: str, payload: dict[str, object]) -> httpx.Response:
        # Send the key in a header, not the URL, so it never appears in request logs
        url = f"{self.BASE_URL}/{model_name}:generateContent"
        return httpx.post(url, json=payload, headers={"x-goog-api-key": self.api_key}, timeout=self.timeout)

    @staticmethod
    def _extract_text(body: dict) -> str:
        candidates = body.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        texts = [str(p.get("text", "")).strip() for p in parts if p.get("text")]
        return "\n".join(t for t in texts if t).strip()

    def generate_answer(
        self,
        query: str,
        context_block: str,
        history: Sequence[dict[str, str]] = (),
        response_language: str = "english",
    ) -> str:
        """Call Google Gemini GenerateContent API with automatic fallback on transient load."""
        if not self.is_configured():
            raise LLMConfigurationError("GEMINI_API_KEY is not configured.")

        payload: dict[str, object] = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": self._build_contents(
                query=query,
                context_block=context_block,
                history=history,
                response_language=response_language,
            ),
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }

        models_to_try = [self.model, *(m for m in self.FALLBACK_MODELS if m != self.model)]
        last_error: str = ""
        for candidate_model in models_to_try:
            try:
                resp = self._post_generate(candidate_model, payload)
            except httpx.RequestError as exc:
                last_error = f"Could not reach Gemini API: {exc}"
                continue

            if resp.status_code in (401, 403):
                raise LLMConfigurationError("Invalid Gemini API key rejected by Google API.")
            if resp.status_code in (429, 503):
                last_error = f"Gemini model {candidate_model} unavailable ({resp.status_code})."
                continue
            if not resp.is_success:
                last_error = f"Gemini API error ({resp.status_code}): {resp.text[:300]}"
                continue

            text = self._extract_text(resp.json())
            if text:
                return text
            last_error = f"Gemini model {candidate_model} returned an empty response."

        raise LLMServiceError(last_error or "Gemini API request failed.")

    def translate_query_to_english(self, query: str, source_language: str) -> str:
        """Translate a non-English medical question into concise English search terms."""
        if not self.is_configured():
            return ""
        payload: dict[str, object] = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "Translate the user's medical question from Urdu or Roman Urdu into "
                            "a concise English medical search query. Output ONLY the English query."
                        )
                    }
                ]
            },
            "contents": [{"role": "user", "parts": [{"text": f"({source_language}) {query}"}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 96},
        }
        try:
            resp = self._post_generate(self.model, payload)
            if resp.is_success:
                return self._extract_text(resp.json())
        except Exception:
            pass
        return ""


def create_llm_client(cfg: Settings) -> LLMProvider:
    """Select the configured LLM client while preserving existing Anthropic support."""
    provider = (cfg.llm_provider or "auto").strip().lower()
    anthropic_key = (cfg.anthropic_api_key or "").strip()
    gemini_key = (cfg.gemini_api_key or "").strip()

    if provider == "anthropic":
        return ClaudeMedicalClient(
            api_key=anthropic_key,
            model=cfg.claude_model,
            max_tokens=cfg.claude_max_tokens,
            temperature=cfg.claude_temperature,
            max_history_turns=cfg.rag_max_history_turns,
        )

    if provider == "gemini":
        effective_key = gemini_key or anthropic_key
        return GeminiMedicalClient(
            api_key=effective_key,
            model=cfg.gemini_model,
            max_tokens=cfg.claude_max_tokens,
            temperature=cfg.claude_temperature,
            max_history_turns=cfg.rag_max_history_turns,
        )

    # Auto mode: honor dedicated GEMINI_API_KEY, standard sk-ant- key, or AQ./AIza Google key.
    if gemini_key:
        return GeminiMedicalClient(
            api_key=gemini_key,
            model=cfg.gemini_model,
            max_tokens=cfg.claude_max_tokens,
            temperature=cfg.claude_temperature,
            max_history_turns=cfg.rag_max_history_turns,
        )
    if anthropic_key.startswith("sk-ant-"):
        return ClaudeMedicalClient(
            api_key=anthropic_key,
            model=cfg.claude_model,
            max_tokens=cfg.claude_max_tokens,
            temperature=cfg.claude_temperature,
            max_history_turns=cfg.rag_max_history_turns,
        )
    if anthropic_key.startswith(("AQ.", "AIza")):
        return GeminiMedicalClient(
            api_key=anthropic_key,
            model=cfg.gemini_model,
            max_tokens=cfg.claude_max_tokens,
            temperature=cfg.claude_temperature,
            max_history_turns=cfg.rag_max_history_turns,
        )

    return ClaudeMedicalClient(
        api_key=anthropic_key,
        model=cfg.claude_model,
        max_tokens=cfg.claude_max_tokens,
        temperature=cfg.claude_temperature,
        max_history_turns=cfg.rag_max_history_turns,
    )
